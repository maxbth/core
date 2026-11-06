"""The Overkiz (by Somfy) integration."""

from collections import defaultdict
from dataclasses import dataclass
from typing import cast

from aiohttp import ClientError
from pyoverkiz.action_queue import ActionQueueSettings
from pyoverkiz.auth.credentials import (
    LocalTokenCredentials,
    RexelTokenCredentials,
    SomfyTokenCredentials,
    UsernamePasswordCredentials,
)
from pyoverkiz.client import OverkizClient, OverkizClientSettings
from pyoverkiz.const import REXEL_OAUTH_CLIENT_ID
from pyoverkiz.enums import (
    APIType,
    OverkizCommand,
    OverkizState,
    Server,
    UIClass,
    UIWidget,
)
from pyoverkiz.exceptions import (
    BadCredentialsError,
    MaintenanceError,
    NoSuchTokenError,
    NotAuthenticatedError,
    ServiceUnavailableError,
    SomfyServiceError,
    TooManyRequestsError,
)
from pyoverkiz.models import Device, PersistedActionGroup
from pyoverkiz.utils import create_local_server_config

from homeassistant.components.application_credentials import (
    ClientCredential,
    async_import_client_credential,
)
from homeassistant.config_entries import ConfigEntry, ConfigEntryState
from homeassistant.const import (
    CONF_HOST,
    CONF_PASSWORD,
    CONF_REGION,
    CONF_TOKEN,
    CONF_USERNAME,
    CONF_VERIFY_SSL,
    Platform,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import (
    ConfigEntryAuthFailed,
    ConfigEntryNotReady,
    OAuth2TokenRequestError,
    OAuth2TokenRequestReauthError,
)
from homeassistant.helpers import (
    config_entry_oauth2_flow,
    config_validation as cv,
    device_registry as dr,
    entity_registry as er,
)
from homeassistant.helpers.aiohttp_client import async_create_clientsession
from homeassistant.helpers.typing import ConfigType

from .const import (
    CONF_API_TYPE,
    CONF_GATEWAY_ID,
    CONF_HUB,
    CONF_REFRESH_TOKEN,
    CONF_SITE_OID,
    DOMAIN,
    LOGGER,
    OVERKIZ_DEVICE_TO_PLATFORM,
    PLATFORMS,
    UPDATE_INTERVAL_ALL_ASSUMED_STATE,
    UPDATE_INTERVAL_LOCAL,
    UPDATE_INTERVAL_SAUTER_SMART_CONTROL,
)
from .coordinator import OverkizDataUpdateCoordinator
from .services import async_setup_services

CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)


@dataclass
class HomeAssistantOverkizData:
    """Overkiz data stored in the runtime data object."""

    coordinator: OverkizDataUpdateCoordinator
    platforms: defaultdict[Platform, list[Device]]
    scenarios: list[PersistedActionGroup]


type OverkizDataConfigEntry = ConfigEntry[HomeAssistantOverkizData]


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Set up the Overkiz component."""
    async_setup_services(hass)
    _async_downgrade_early_hybrid_entries(hass)

    # Auto-import Rexel's fixed public OAuth2 client (PKCE, no secret).
    await async_import_client_credential(
        hass,
        DOMAIN,
        ClientCredential(REXEL_OAUTH_CLIENT_ID, "", name="Rexel"),
    )

    return True


@callback
def _async_downgrade_early_hybrid_entries(hass: HomeAssistant) -> None:
    """Move entries from early hybrid builds back to config entry version 1.

    An early hybrid mode build stored the API type suffixed unique_id at
    version 2.1. Home Assistant refuses to load entries with a higher major
    version than the config flow, so this runs before any entry is set up.
    Version 1.2 resumes the regular migrations: those builds already
    rewrote the StrEnum entity unique_ids, and the API type suffix step
    skips unique_ids that already carry one.
    """
    for entry in hass.config_entries.async_entries(DOMAIN):
        if entry.version == 2 and entry.minor_version == 1:
            LOGGER.info(
                "Moving entry %s from early hybrid version 2.1 to version 1.2",
                entry.title,
            )
            hass.config_entries.async_update_entry(entry, version=1, minor_version=2)


async def create_client(
    hass: HomeAssistant, entry: OverkizDataConfigEntry
) -> OverkizClient:
    """Create the Overkiz client matching the API type of a config entry."""
    # Local API
    if entry.data.get(CONF_API_TYPE, APIType.CLOUD) == APIType.LOCAL:
        return create_local_client(
            hass,
            host=entry.data[CONF_HOST],
            token=entry.data[CONF_TOKEN],
            verify_ssl=entry.data[CONF_VERIFY_SSL],
        )

    # Rexel Cloud API (OAuth2)
    if entry.data.get(CONF_HUB) == Server.REXEL:
        return await create_rexel_client(hass, entry)

    # Somfy multi-account Cloud API (resumable token)
    if entry.data.get(CONF_HUB) == Server.SOMFY:
        return await create_somfy_client(hass, entry)

    # Overkiz Cloud API
    return create_cloud_client(
        hass,
        username=entry.data[CONF_USERNAME],
        password=entry.data[CONF_PASSWORD],
        server=entry.data[CONF_HUB],
    )


async def async_setup_entry(hass: HomeAssistant, entry: OverkizDataConfigEntry) -> None:
    """Set up Overkiz from a config entry."""
    api_type = entry.data.get(CONF_API_TYPE, APIType.CLOUD)
    client = await create_client(hass, entry)

    try:
        await client.login()
        setup = await client.get_setup()

        # Hybrid mode: cloud only exposes devices not in local
        devices = setup.devices
        if api_type == APIType.CLOUD:
            local_entry = _find_hybrid_local_entry(hass, entry)
            if local_entry:
                # Wait for local to be loaded before filtering devices out
                if local_entry.state in (
                    ConfigEntryState.NOT_LOADED,
                    ConfigEntryState.SETUP_IN_PROGRESS,
                ):
                    raise ConfigEntryNotReady(
                        "Waiting for local API entry to load first"
                    )

                original_count = len(devices)
                devices = _hybrid_filter_local_devices(local_entry, devices)
                filtered_count = original_count - len(devices)

                if filtered_count > 0:
                    LOGGER.debug(
                        "Filtered %d devices from cloud entry (managed by local entry)",
                        filtered_count,
                    )

        # Local API does expose scenarios, but they are not functional.
        # Tracked in https://github.com/Somfy-Developer/Somfy-TaHoma-Developer-Mode/issues/21
        if api_type == APIType.CLOUD:
            scenarios = await client.get_action_groups()
        else:
            scenarios = []
    except (
        BadCredentialsError,
        NoSuchTokenError,
        NotAuthenticatedError,
        OAuth2TokenRequestReauthError,
    ) as exception:
        raise ConfigEntryAuthFailed("Invalid authentication") from exception
    except TooManyRequestsError as exception:
        raise ConfigEntryNotReady("Too many requests, try again later") from exception
    except OAuth2TokenRequestError as exception:
        raise ConfigEntryNotReady("Failed to refresh OAuth2 token") from exception
    except (TimeoutError, ClientError) as exception:
        raise ConfigEntryNotReady("Failed to connect") from exception
    except MaintenanceError as exception:
        raise ConfigEntryNotReady("Server is down for maintenance") from exception
    except ServiceUnavailableError as exception:
        raise ConfigEntryNotReady("Server is unavailable") from exception
    except SomfyServiceError as exception:
        raise ConfigEntryNotReady("Somfy service error") from exception

    coordinator = OverkizDataUpdateCoordinator(
        hass,
        entry,
        LOGGER,
        client=client,
        devices=devices,
        gateways=setup.gateways,
        places=setup.root_place,
    )

    await coordinator.async_config_entry_first_refresh()

    if coordinator.is_stateless:
        LOGGER.debug(
            "All devices have an assumed state."
            " Update interval has been reduced to: %s",
            UPDATE_INTERVAL_ALL_ASSUMED_STATE,
        )
        coordinator.set_update_interval(UPDATE_INTERVAL_ALL_ASSUMED_STATE)

    if api_type == APIType.LOCAL:
        LOGGER.debug(
            "Devices connect via Local API. Update interval has been reduced to: %s",
            UPDATE_INTERVAL_LOCAL,
        )
        coordinator.set_update_interval(UPDATE_INTERVAL_LOCAL)

    if entry.data[CONF_HUB] == Server.SAUTER_SMART_CONTROL:
        LOGGER.debug(
            "Sauter Smart Control listening sessions expire within 30 seconds."
            " Update interval has been reduced to: %s",
            UPDATE_INTERVAL_SAUTER_SMART_CONTROL,
        )
        coordinator.set_update_interval(UPDATE_INTERVAL_SAUTER_SMART_CONTROL)

    platforms: defaultdict[Platform, list[Device]] = defaultdict(list)

    entry.runtime_data = HomeAssistantOverkizData(
        coordinator=coordinator, platforms=platforms, scenarios=scenarios
    )

    # Map Overkiz entities to Home Assistant platform
    for device in coordinator.data.values():
        if platform := OVERKIZ_DEVICE_TO_PLATFORM.get(
            device.widget
        ) or OVERKIZ_DEVICE_TO_PLATFORM.get(device.ui_class):
            platforms[platform].append(device)

    device_registry = dr.async_get(hass)

    registered_gateway_ids = {gateway.id for gateway in setup.gateways}

    for gateway in setup.gateways:
        device_registry.async_get_or_create(
            config_entry_id=entry.entry_id,
            identifiers={(DOMAIN, gateway.id)},
            model=gateway.type.beautify_name if gateway.type else None,
            model_id=str(gateway.type),
            manufacturer=client.server_config.manufacturer,
            name=gateway.type.beautify_name if gateway.type else gateway.id,
            sw_version=gateway.connectivity.protocol_version,
            hw_version=f"{gateway.type}:{gateway.sub_type}"
            if gateway.type and gateway.sub_type
            else None,
            configuration_url=client.server_config.configuration_url,
        )

    # Some devices reference a gateway that is not part of setup.gateways
    # (e.g. a secondary box hosting a device). Register a device for each such
    # gateway so the via_device link of its child devices resolves.
    for gateway_id in {
        device.identifier.gateway_id for device in coordinator.data.values()
    } - registered_gateway_ids:
        device_registry.async_get_or_create(
            config_entry_id=entry.entry_id,
            identifiers={(DOMAIN, gateway_id)},
            manufacturer=client.server_config.manufacturer,
            name=gateway_id,
            configuration_url=client.server_config.configuration_url,
        )

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)


async def async_unload_entry(
    hass: HomeAssistant, entry: OverkizDataConfigEntry
) -> None:
    """Unload a config entry."""
    await hass.config_entries.async_unload_platforms_or_raise(entry, PLATFORMS)


async def async_migrate_entry(
    hass: HomeAssistant, entry: OverkizDataConfigEntry
) -> None:
    """Migrate old entry."""

    if entry.version == 1 and entry.minor_version < 2:
        await _async_migrate_strenum_unique_ids(hass, entry)
        hass.config_entries.async_update_entry(entry, minor_version=2)

    if entry.version == 1 and entry.minor_version < 3:
        entity_registry = er.async_get(hass)
        legacy_suffix = f"-{OverkizCommand.GO_TO_ALIAS}"
        legacy_buttons = [
            entity_entry
            for entity_entry in er.async_entries_for_config_entry(
                entity_registry, entry.entry_id
            )
            if entity_entry.domain == Platform.BUTTON
            and entity_entry.unique_id.endswith(legacy_suffix)
        ]

        # The legacy button hardcoded alias id 1, which is the favorite1 ("My
        # position") slot. Devices advertising any other type never had a working
        # button, so those entities have no counterpart to migrate to.
        devices_with_favorite: set[str] = set()
        if legacy_buttons:
            # Whether a legacy button has a counterpart depends on the aliases the
            # device advertises, so this needs the devices from the API.
            client = await create_client(hass, entry)
            try:
                await client.login(register_event_listener=False)
                setup = await client.get_setup()
            except (
                BadCredentialsError,
                NoSuchTokenError,
                NotAuthenticatedError,
                OAuth2TokenRequestReauthError,
            ):
                # Reauth is not started for a failed migration, so drop the legacy
                # buttons instead of blocking setup, which then starts reauth.
                LOGGER.warning(
                    "Could not authenticate to migrate goToAlias buttons, removing them"
                )
            except (
                TooManyRequestsError,
                OAuth2TokenRequestError,
                TimeoutError,
                ClientError,
                MaintenanceError,
                ServiceUnavailableError,
                SomfyServiceError,
            ) as exception:
                raise ConfigEntryNotReady(
                    "Failed to fetch devices for migration"
                ) from exception
            else:
                devices_with_favorite = {
                    device.device_url
                    for device in setup.devices
                    if any(
                        alias.type == "favorite1"
                        for alias in device.get_supported_aliases()
                    )
                }

        for entity_entry in legacy_buttons:
            if entity_entry.unique_id.removesuffix(legacy_suffix) in (
                devices_with_favorite
            ):
                new_unique_id = f"{entity_entry.unique_id}_favorite1"
                LOGGER.debug(
                    "Migrating entity '%s' unique_id from '%s' to '%s'",
                    entity_entry.entity_id,
                    entity_entry.unique_id,
                    new_unique_id,
                )
                entity_registry.async_update_entity(
                    entity_entry.entity_id, new_unique_id=new_unique_id
                )
                continue

            LOGGER.debug(
                "Removing entity '%s', device does not expose a favorite1 alias",
                entity_entry.entity_id,
            )
            entity_registry.async_remove(entity_entry.entity_id)

        hass.config_entries.async_update_entry(entry, minor_version=3)

    if entry.version == 1 and entry.minor_version < 4:
        # Suffix the unique_id with the API type so a local and a cloud entry
        # can exist for the same gateway (hybrid mode).
        api_type = entry.data.get(CONF_API_TYPE, APIType.CLOUD)
        old_unique_id = entry.unique_id

        # Early hybrid builds stored the suffixed unique_id at minor version 2,
        # so skip entries that already carry an API type suffix.
        if old_unique_id and not old_unique_id.endswith(
            (f"-{APIType.LOCAL}", f"-{APIType.CLOUD}")
        ):
            new_unique_id = f"{old_unique_id}-{api_type}"
            hass.config_entries.async_update_entry(entry, unique_id=new_unique_id)
            LOGGER.info(
                "Migrated Overkiz entry unique_id from %s to %s",
                old_unique_id,
                new_unique_id,
            )

        hass.config_entries.async_update_entry(entry, minor_version=4)


async def _async_migrate_strenum_unique_ids(
    hass: HomeAssistant, config_entry: OverkizDataConfigEntry
) -> None:
    """Migrate entities to the StrEnum-style unique IDs."""
    entity_registry = er.async_get(hass)

    # Map enum members renamed in pyoverkiz 2.0 to their current names.
    renamed_enum_members = {"TSKALARM_CONTROLLER": "TSK_ALARM_CONTROLLER"}

    @callback
    def update_unique_id(entry: er.RegistryEntry) -> dict[str, str] | None:
        # Python 3.11 treats (str, Enum) and StrEnum
        # differently. Since pyOverkiz switched to StrEnum, we
        # need to rewrite the unique ids once to the new style.
        #
        # OverkizState.CORE_DISCRETE_RSSI_LEVEL
        #   -> core:DiscreteRSSILevelState
        # UIWidget.TSKALARM_CONTROLLER
        #   -> TSKAlarmController
        # UIClass.ON_OFF -> OnOff
        if (key := entry.unique_id.split("-")[-1]).startswith(
            ("OverkizState", "UIWidget", "UIClass")
        ):
            state = key.split(".")[1]
            state = renamed_enum_members.get(state, state)
            new_key = ""

            if key.startswith("UIClass"):
                new_key = UIClass[state]
            elif key.startswith("UIWidget"):
                new_key = UIWidget[state]
            else:
                new_key = OverkizState[state]

            new_unique_id = entry.unique_id.replace(key, new_key)

            LOGGER.debug(
                "Migrating entity '%s' unique_id from '%s' to '%s'",
                entry.entity_id,
                entry.unique_id,
                new_unique_id,
            )

            if existing_entity_id := entity_registry.async_get_entity_id(
                entry.domain, entry.platform, new_unique_id
            ):
                LOGGER.debug(
                    "Cannot migrate to unique_id '%s', already"
                    " exists for '%s'. Entity will be removed",
                    new_unique_id,
                    existing_entity_id,
                )
                entity_registry.async_remove(entry.entity_id)

                return None

            return {
                "new_unique_id": new_unique_id,
            }

        return None

    await er.async_migrate_entries(hass, config_entry.entry_id, update_unique_id)


def create_local_client(
    hass: HomeAssistant, host: str, token: str, verify_ssl: bool
) -> OverkizClient:
    """Create Overkiz local client."""
    session = async_create_clientsession(hass, verify_ssl=verify_ssl)

    return OverkizClient(
        server=create_local_server_config(host=host),
        credentials=LocalTokenCredentials(token),
        session=session,
        verify_ssl=verify_ssl,
        settings=OverkizClientSettings(
            action_queue=ActionQueueSettings(), default_rts_command_duration=0
        ),
    )


def create_cloud_client(
    hass: HomeAssistant, username: str, password: str, server: Server
) -> OverkizClient:
    """Create Overkiz cloud client."""
    # To allow users with multiple accounts/hubs, we create a
    # new session so they have separate cookies
    session = async_create_clientsession(hass)

    return OverkizClient(
        server=server,
        credentials=UsernamePasswordCredentials(username, password),
        session=session,
        settings=OverkizClientSettings(
            action_queue=ActionQueueSettings(), default_rts_command_duration=0
        ),
    )


async def create_rexel_client(
    hass: HomeAssistant, entry: OverkizDataConfigEntry
) -> OverkizClient:
    """Create Overkiz Rexel client backed by a Home Assistant OAuth2 session."""
    implementation = (
        await config_entry_oauth2_flow.async_get_config_entry_implementation(
            hass, entry
        )
    )
    oauth_session = config_entry_oauth2_flow.OAuth2Session(hass, entry, implementation)

    async def async_get_token() -> str:
        """Return a valid access token, refreshing and persisting as needed."""
        await oauth_session.async_ensure_token_valid()
        return cast(str, oauth_session.token["access_token"])

    return OverkizClient(
        server=Server.REXEL,
        credentials=RexelTokenCredentials(
            access_token_callback=async_get_token,
            gateway_id=entry.data[CONF_GATEWAY_ID],
        ),
        session=async_create_clientsession(hass),
        settings=OverkizClientSettings(
            action_queue=ActionQueueSettings(), default_rts_command_duration=0
        ),
    )


async def create_somfy_client(
    hass: HomeAssistant, entry: OverkizDataConfigEntry
) -> OverkizClient:
    """Create an Overkiz client for a Somfy multi-account, resumed from a token."""

    async def on_token_refresh(refresh_token: str) -> None:
        """Persist the rotated Somfy refresh token back to the config entry."""
        hass.config_entries.async_update_entry(
            entry,
            data={**entry.data, CONF_REFRESH_TOKEN: refresh_token},
        )

    return OverkizClient(
        server=Server.SOMFY,
        credentials=SomfyTokenCredentials(
            refresh_token=entry.data[CONF_REFRESH_TOKEN],
            site_oid=entry.data[CONF_SITE_OID],
            region=entry.data[CONF_REGION],
            gateway_id=entry.data[CONF_GATEWAY_ID],
            on_token_refresh=on_token_refresh,
        ),
        session=async_create_clientsession(hass),
        settings=OverkizClientSettings(
            action_queue=ActionQueueSettings(), default_rts_command_duration=0
        ),
    )


def _get_gateway_id_from_unique_id(unique_id: str | None) -> str | None:
    """Extract gateway ID from unique_id (format: 'XXXX-XXXX-XXXX-local/cloud')."""
    if not unique_id:
        return None
    return unique_id.rsplit("-", 1)[0]


def _find_hybrid_local_entry(
    hass: HomeAssistant,
    entry: OverkizDataConfigEntry,
) -> OverkizDataConfigEntry | None:
    """Find a local entry for the same gateway.

    Returns the local entry if one exists for the same gateway, None otherwise.
    """
    gateway_id = _get_gateway_id_from_unique_id(entry.unique_id)

    for other_entry in hass.config_entries.async_entries(DOMAIN):
        if other_entry.entry_id == entry.entry_id:
            continue
        if other_entry.data.get(CONF_API_TYPE) != APIType.LOCAL:
            continue
        if _get_gateway_id_from_unique_id(other_entry.unique_id) != gateway_id:
            continue
        return other_entry

    return None


def _hybrid_filter_local_devices(
    local_entry: OverkizDataConfigEntry,
    devices: list[Device],
) -> list[Device]:
    """Filter out devices already managed by a local entry.

    Returns a filtered list of devices excluding those managed by the local entry.
    """
    if not hasattr(local_entry, "runtime_data") or not local_entry.runtime_data:
        return devices

    local_device_urls = set(local_entry.runtime_data.coordinator.devices.keys())

    if not local_device_urls:
        return devices

    return [d for d in devices if d.device_url not in local_device_urls]
