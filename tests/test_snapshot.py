"""Where a command was heard, and which room an entity is in."""

from __future__ import annotations

from homeassistant.components import conversation
from homeassistant.components.homeassistant.exposed_entities import async_expose_entity
from homeassistant.const import STATE_UNAVAILABLE, EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant.common import MockConfigEntry

from custom_components.confident_assist.core.snapshot import (
    async_heard_in,
    async_snapshot,
)


async def test_a_satellite_with_no_area_is_heard_in_its_device_area(
    hass: HomeAssistant,
) -> None:
    hall = ar.async_get(hass).async_get_or_create("Hall")
    owner = MockConfigEntry(domain="test")
    owner.add_to_hass(hass)
    device = dr.async_get(hass).async_get_or_create(
        config_entry_id=owner.entry_id, identifiers={("test", "satellite")}
    )
    dr.async_get(hass).async_update_device(device.id, area_id=hall.id)
    satellite = er.async_get(hass).async_get_or_create(
        "assist_satellite", "test", "satellite", device_id=device.id
    )
    assert async_heard_in(hass, satellite.entity_id, None) == hall.id


async def test_an_entity_takes_the_area_of_its_device(hass: HomeAssistant) -> None:
    kitchen = ar.async_get(hass).async_get_or_create("Kitchen")
    owner = MockConfigEntry(domain="test")
    owner.add_to_hass(hass)
    devices = dr.async_get(hass)
    lamp = devices.async_get_or_create(
        config_entry_id=owner.entry_id, identifiers={("test", "lamp")}
    )
    devices.async_update_device(lamp.id, area_id=kitchen.id)
    entities = er.async_get(hass)
    entity_id = entities.async_get_or_create(
        "light", "test", "lamp", device_id=lamp.id
    ).entity_id
    hass.states.async_set(entity_id, "off")
    async_expose_entity(hass, conversation.DOMAIN, entity_id, True)

    snapshot = async_snapshot(hass, 10)

    assert [(e.entity_id, e.area) for e in snapshot.entities] == [(entity_id, "Kitchen")]


async def test_settings_and_unavailable_entities_are_left_out(
    hass: HomeAssistant,
) -> None:
    entities = er.async_get(hass)
    lamp = entities.async_get_or_create("light", "test", "lamp").entity_id
    setting = entities.async_get_or_create(
        "switch", "test", "led", entity_category=EntityCategory.CONFIG
    ).entity_id
    gone = entities.async_get_or_create("light", "test", "gone").entity_id
    hass.states.async_set(lamp, "off", {"friendly_name": "Lamp"})
    hass.states.async_set(setting, "on", {"friendly_name": "Status LED"})
    hass.states.async_set(gone, STATE_UNAVAILABLE, {"friendly_name": "Porch light"})
    for entity_id in (lamp, setting, gone):
        async_expose_entity(hass, conversation.DOMAIN, entity_id, True)

    snapshot = async_snapshot(hass, 10)

    assert [e.entity_id for e in snapshot.entities] == [lamp]
    # Hidden, so "the porch light" cannot land on the lamp.
    assert {"Status LED", "Porch light"} <= set(snapshot.hidden_names)


async def test_no_device_state_is_sent(hass: HomeAssistant) -> None:
    hass.states.async_set("light.lamp", "on", {"friendly_name": "Lamp"})
    async_expose_entity(hass, conversation.DOMAIN, "light.lamp", True)

    snapshot = async_snapshot(hass, 10)

    assert snapshot.as_input()["entities"] == [
        {
            "entity_id": "light.lamp",
            "name": "Lamp",
            "domain": "light",
            "area": "unassigned",
        }
    ]
    assert snapshot.entities[0].as_option() == "Lamp (light)"
