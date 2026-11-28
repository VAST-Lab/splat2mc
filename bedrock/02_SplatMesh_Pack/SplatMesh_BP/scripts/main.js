import { world, system, ItemStack } from "@minecraft/server";
import { ActionFormData, FormCancelationReason } from "@minecraft/server-ui";

const PACK_TITLE = "02_SplatMesh_Pack (TSDF High-to-Low 3D Mesh)";
const PACK_SUBTITLE = "TSDF Splat Mesh + Multi-View Connected UV Bake (16000 tris @ 2048px)";
const CMD_PREFIX = "polymesh";
const ENTITY_ID = "custom:poly_gem";
const ITEM_PREFIX = "custom:poly_gem_item_";
const ICON_PREFIX = "textures/items/poly_gem_";
const MENU_ITEM_ID = "custom:polymesh_menu";
const CATALOG_NAME = "PolyMesh Gem Catalog";
const GEM_NAMES = ["Calcite", "Florite", "Geode Round", "Gold Nugget", "Iron Stone Quartz", "Malachite", "Purple Quartz", "Red Flat 01", "Rhodochrosite", "Sphalerite", "Turqouise", "Weloganite", "White Crystal Quartz", "White Orange Quartz"];
const PRIMARY_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
const SLUG_MAP = {"calcite": 0, "florite": 1, "geode_round": 2, "gold_nugget": 3, "iron_stone_quartz": 4, "malachite": 5, "purple_quartz": 6, "red_flat_01": 7, "rhodochrosite": 8, "sphalerite": 9, "turqouise": 10, "weloganite": 11, "white_crystal_quartz": 12, "white_orange_quartz": 13, "0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10, "11": 11, "12": 12, "13": 13};

const interactCooldown = new Map();
const greetedPlayers = new Set();

function canInteract(player) {
	const now = system.currentTick;
	const last = interactCooldown.get(player.id) ?? -10;
	if (now - last < 5) return false;
	interactCooldown.set(player.id, now);
	return true;
}

function createGemItem(variant) {
	const st = new ItemStack(`${ITEM_PREFIX}${variant}`, 1);
	st.nameTag = `§r§d✦ ${GEM_NAMES[variant]}`;
	st.setLore([
		`§7${PACK_TITLE}`,
		"§eInteract on any block to place",
		"§bInteract gem to adjust | §8Crouch + Interact to pick up"
	]);
	return st;
}

function addOrDropItem(player, itemStack, dropLocation = player.location) {
	const inv = player.getComponent("minecraft:inventory")?.container;
	if (inv) {
		const leftover = inv.addItem(itemStack);
		if (leftover) {
			player.dimension.spawnItem(leftover, dropLocation);
		}
	} else {
		player.dimension.spawnItem(itemStack, dropLocation);
	}
}

function hasItem(container, typeId) {
	for (let i = 0; i < container.size; i++) {
		const item = container.getItem(i);
		if (item && item.typeId === typeId) return true;
	}
	return false;
}

function ensureCatalogItem(player) {
	const inv = player.getComponent("minecraft:inventory")?.container;
	if (!inv || hasItem(inv, MENU_ITEM_ID)) return false;
	const menuStack = new ItemStack(MENU_ITEM_ID, 1);
	menuStack.nameTag = `§r§b✦ ${CATALOG_NAME}`;
	menuStack.setLore([
		`§7${PACK_TITLE}`,
		"§eRight-Click / Use to open Gem Menu"
	]);
	inv.addItem(menuStack);
	return true;
}

function giveGemItem(player, variant) {
	addOrDropItem(player, createGemItem(variant));
	player.dimension.playSound("random.pop", player.location, { volume: 0.9, pitch: 1.25 });
	player.onScreenDisplay.setActionBar(`§aAdded §f${GEM_NAMES[variant]} §ato inventory`);
}

function giveGemBatch(player, indices) {
	for (const idx of indices) {
		addOrDropItem(player, createGemItem(idx));
	}
	player.dimension.playSound("random.levelup", player.location, { volume: 0.6, pitch: 1.4 });
	player.onScreenDisplay.setActionBar(`§aAdded ${indices.length} gems to inventory!`);
}

function clearSpawnedGems(player) {
	const ents = player.dimension.getEntities({ type: ENTITY_ID });
	for (const e of ents) e.remove();
	player.dimension.playSound("random.fizz", player.location, { volume: 0.5, pitch: 1.2 });
	player.onScreenDisplay.setActionBar(`§eCleared ${ents.length} placed gem(s).`);
}

const DISPLAY_SCALES = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0];
const DISPLAY_TILTS = [0, 30, 45, 60, 90];

function computePlayerFacingYaw(player) {
	const rot = player.getRotation();
	return (Math.round((((-rot.y + 180) % 360 + 360) % 360) / 45) * 45) % 360;
}

function toggleAllPlacedProperty(player, propName, labelOn, labelOff) {
	const ents = player.dimension.getEntities({ type: ENTITY_ID });
	if (ents.length === 0) {
		player.onScreenDisplay.setActionBar("§7No placed gems found in this dimension.");
		return;
	}
	const allOn = ents.every((e) => Boolean(e.getProperty(propName)));
	const nextVal = !allOn;
	for (const e of ents) {
		e.setProperty(propName, nextVal);
	}
	player.dimension.playSound("block.amethyst_block.chime", player.location, { volume: 0.9, pitch: nextVal ? 1.25 : 0.9 });
	player.onScreenDisplay.setActionBar(`${nextVal ? labelOn : labelOff} §7(${ents.length} gem(s))`);
}

function applyDisplayCommand(player, msg) {
	const ents = player.dimension.getEntities({ type: ENTITY_ID });
	if (ents.length === 0) {
		player.onScreenDisplay.setActionBar("§7No placed gems found in this dimension.");
		return;
	}
	const parts = msg.split(/\s+/);
	const sub = parts[0] ?? "";
	if (sub === "spin") {
		for (const e of ents) e.setProperty("splat:spin", true);
		player.onScreenDisplay.setActionBar(`§b⟳ Turntable Spin: §aON §7(${ents.length})`);
	} else if (sub === "nospin") {
		for (const e of ents) e.setProperty("splat:spin", false);
		player.onScreenDisplay.setActionBar(`§b⟳ Turntable Spin: §7OFF §7(${ents.length})`);
	} else if (sub === "studio") {
		for (const e of ents) e.setProperty("splat:studio_lit", true);
		player.onScreenDisplay.setActionBar(`§e☀ Studio Lighting: §aON §7(${ents.length})`);
	} else if (sub === "world") {
		for (const e of ents) e.setProperty("splat:studio_lit", false);
		player.onScreenDisplay.setActionBar(`§b☀ World Lighting: §aON §7(${ents.length})`);
	} else if (sub === "reset") {
		for (const e of ents) {
			e.setProperty("splat:yaw", 0.0);
			e.setProperty("splat:pitch", 0.0);
			e.setProperty("splat:scale", 1.0);
			e.setProperty("splat:spin", false);
			e.setProperty("splat:studio_lit", false);
		}
		player.onScreenDisplay.setActionBar(`§a↺ Reset pose for ${ents.length} gem(s)`);
	} else if (sub === "scale" && parts.length >= 2) {
		const val = parseFloat(parts[1]);
		if (Number.isNaN(val)) {
			player.sendMessage("§cUsage: /scriptevent " + CMD_PREFIX + ":display scale <0.25..4.0>");
			return;
		}
		const clamped = Math.max(0.25, Math.min(4.0, val));
		for (const e of ents) e.setProperty("splat:scale", clamped);
		player.onScreenDisplay.setActionBar(`§a⤢ Scale set to ${clamped.toFixed(2)}× (${ents.length})`);
	} else if (sub === "tilt" && parts.length >= 2) {
		const deg = parseFloat(parts[1]);
		if (Number.isNaN(deg)) {
			player.sendMessage("§cUsage: /scriptevent " + CMD_PREFIX + ":display tilt <-90..90>");
			return;
		}
		const clamped = Math.max(-90.0, Math.min(90.0, deg));
		for (const e of ents) e.setProperty("splat:pitch", clamped);
		player.onScreenDisplay.setActionBar(`§a∠ Display Tilt set to ${Math.round(clamped)}° (${ents.length})`);
	} else {
		player.sendMessage(`§eUsage: /scriptevent ${CMD_PREFIX}:display <spin|nospin|studio|world|scale <n>|tilt <deg>|reset>`);
	}
}

export async function openGemDisplayMenu(player, target) {
	if (!target.isValid()) return;
	const variant = target.getComponent("minecraft:variant")?.value ?? 0;
	const clampedVariant = Math.max(0, Math.min(GEM_NAMES.length - 1, variant));
	const gemName = GEM_NAMES[clampedVariant];
	const yaw = Math.round(Number(target.getProperty("splat:yaw") ?? 0));
	const pitch = Math.round(Number(target.getProperty("splat:pitch") ?? 0));
	const scale = Number(Number(target.getProperty("splat:scale") ?? 1.0).toFixed(2));
	const spin = Boolean(target.getProperty("splat:spin"));
	const studioLit = Boolean(target.getProperty("splat:studio_lit"));

	const form = new ActionFormData()
		.title(`✦ ${gemName}`)
		.body(
			`§7Yaw: §f${yaw}°  §7|  Tilt: §f${pitch}°  §7|  Scale: §f${scale}×\n` +
			`§7Spin: ${spin ? "§aON" : "§7OFF"}  §7|  Lighting: ${studioLit ? "§eStudio" : "§bWorld"}\n` +
			"§8Tip: Crouch + Interact picks up gem immediately."
		);

	form.button("↻ Rotate +45°");
	form.button("↺ Rotate -45°");
	form.button(spin ? "⟳ Turntable Spin: §aON" : "⟳ Turntable Spin: §7OFF");
	form.button(studioLit ? "☀ Lighting: §eStudio" : "☀ Lighting: §bWorld");
	form.button(`⤢ Cycle Size (${scale}×)`);
	form.button(`∠ Cycle Display Tilt (${pitch}°)`);
	form.button("↺ Reset Pose");
	form.button("§a✋ Pick Up Gem");

	const res = await showFormWhenReady(player, form);
	if (!res || res.canceled || res.selection === undefined || !target.isValid()) return;

	const sel = res.selection;
	const loc = target.location;
	const dim = target.dimension;

	if (sel === 7) {
		target.remove();
		addOrDropItem(player, createGemItem(clampedVariant), loc);
		dim.playSound("random.pop", loc, { volume: 0.9, pitch: 1.25 });
		player.onScreenDisplay.setActionBar(`§aPicked up §f${gemName}`);
		return;
	}

	if (sel === 0) {
		const nextYaw = ((yaw + 45) % 360 + 360) % 360;
		target.setProperty("splat:yaw", nextYaw);
		player.onScreenDisplay.setActionBar(`§b↻ Yaw: §f${nextYaw}°`);
	} else if (sel === 1) {
		const nextYaw = ((yaw - 45) % 360 + 360) % 360;
		target.setProperty("splat:yaw", nextYaw);
		player.onScreenDisplay.setActionBar(`§b↺ Yaw: §f${nextYaw}°`);
	} else if (sel === 2) {
		const nextSpin = !spin;
		target.setProperty("splat:spin", nextSpin);
		player.onScreenDisplay.setActionBar(`§b⟳ Turntable Spin: ${nextSpin ? "§aON" : "§7OFF"}`);
	} else if (sel === 3) {
		const nextLit = !studioLit;
		target.setProperty("splat:studio_lit", nextLit);
		player.onScreenDisplay.setActionBar(`§e☀ Lighting: ${nextLit ? "§eStudio" : "§bWorld"}`);
	} else if (sel === 4) {
		const curIdx = DISPLAY_SCALES.findIndex((s) => Math.abs(s - scale) < 0.05);
		const nextScale = DISPLAY_SCALES[(curIdx + 1) % DISPLAY_SCALES.length];
		target.setProperty("splat:scale", nextScale);
		player.onScreenDisplay.setActionBar(`§a⤢ Size: §f${nextScale}×`);
	} else if (sel === 5) {
		const curIdx = DISPLAY_TILTS.findIndex((t) => Math.abs(t - pitch) <= 5);
		const nextPitch = DISPLAY_TILTS[(curIdx + 1) % DISPLAY_TILTS.length];
		target.setProperty("splat:pitch", nextPitch);
		player.onScreenDisplay.setActionBar(`§a∠ Tilt: §f${nextPitch}°`);
	} else if (sel === 6) {
		target.setProperty("splat:yaw", 0.0);
		target.setProperty("splat:pitch", 0.0);
		target.setProperty("splat:scale", 1.0);
		target.setProperty("splat:spin", false);
		target.setProperty("splat:studio_lit", false);
		player.onScreenDisplay.setActionBar(`§a↺ Reset pose for §f${gemName}`);
	}

	dim.playSound("block.amethyst_block.chime", loc, { volume: 0.75, pitch: 1.25 });
	await system.waitTicks(2);
	if (player.isValid() && target.isValid()) {
		openGemDisplayMenu(player, target);
	}
}

async function showFormWhenReady(player, form, attempts = 15) {
	for (let i = 0; i < attempts; i++) {
		if (!player.isValid()) return null;
		const res = await form.show(player);
		if (!res.canceled || res.cancelationReason !== FormCancelationReason.UserBusy) {
			return res;
		}
		await system.waitTicks(4);
	}
	return null;
}

export async function openGemMenu(player) {
	const form = new ActionFormData()
		.title(`✦ ${CATALOG_NAME}`)
		.body("§7Select a gem to add to your inventory.\n§8Place: Interact block | Adjust: Interact gem | Pick up: Crouch + Interact");

	form.button("\u00a7a\u2726 Give All 14 Gems", `${ICON_PREFIX}0`);
	for (let i = 0; i < GEM_NAMES.length; i++) {
		form.button(GEM_NAMES[i], `${ICON_PREFIX}${i}`);
	}
	form.button("§e☀ Toggle Studio Lighting (All Placed)");
	form.button("§b⟳ Toggle Turntable Spin (All Placed)");
	form.button("§c✕ Clear Placed Gems");

	const res = await showFormWhenReady(player, form);
	if (!res || res.canceled || res.selection === undefined) return;

	const sel = res.selection;
	if (sel === 0) {
		giveGemBatch(player, PRIMARY_INDICES);
	} else if (sel >= 1 && sel <= GEM_NAMES.length) {
		giveGemItem(player, sel - 1);
	} else if (sel === GEM_NAMES.length + 1) {
		toggleAllPlacedProperty(player, "splat:studio_lit", "§e☀ Studio Lighting: §aON", "§b☀ World Lighting: §aON");
	} else if (sel === GEM_NAMES.length + 2) {
		toggleAllPlacedProperty(player, "splat:spin", "§b⟳ Turntable Spin: §aON", "§b⟳ Turntable Spin: §7OFF");
	} else if (sel === GEM_NAMES.length + 3) {
		clearSpawnedGems(player);
	}
}

export function initPlayer(player) {
	ensureCatalogItem(player);
	player.sendMessage(
		`§b✦ [${PACK_TITLE}] §7Right-click §e${CATALOG_NAME} §7(or §f/scriptevent ${CMD_PREFIX}:menu§7) to pick gems. §8(/scriptevent ${CMD_PREFIX}:help)`
	);
}

export function printPackHelp(player) {
	player.sendMessage(`§b§l[${PACK_TITLE}] §r§7- ${PACK_SUBTITLE}`);
	player.sendMessage(`  §e/scriptevent ${CMD_PREFIX}:menu §7- Open Gem Picker UI | §e:items §7- Give primary gems`);
	player.sendMessage(`  §a/scriptevent ${CMD_PREFIX}:spawn <0-${GEM_NAMES.length - 1}> §7- Spawn in front | §e:clear §7- Clear`);
	player.sendMessage(`  §d/scriptevent ${CMD_PREFIX}:display <spin|nospin|studio|world|scale <n>|tilt <deg>|reset>`);
	player.sendMessage("\u00a7dControls: \u00a7fInteract Block \u00a77to Place | \u00a7fInteract Gem \u00a77to Rotate/Scale/Light | \u00a7fCrouch + Interact \u00a77to Pick Up");
}

// Compact startup notice + Catalog item when player spawns (or after /reload)
world.afterEvents.playerSpawn.subscribe((event) => {
	const player = event.player;
	if (!player || greetedPlayers.has(player.id)) return;
	greetedPlayers.add(player.id);
	system.runTimeout(() => {
		if (player.isValid()) {
			initPlayer(player);
		}
	}, 40);
});

system.runTimeout(() => {
	for (const player of world.getAllPlayers()) {
		if (!greetedPlayers.has(player.id)) {
			greetedPlayers.add(player.id);
			initPlayer(player);
		}
	}
}, 60);

// 0. CATALOG MENU TRIGGER: Right-Click / Use Catalog item in air
world.beforeEvents.itemUse.subscribe((event) => {
	const { source: player, itemStack } = event;
	if (!itemStack || itemStack.typeId !== MENU_ITEM_ID) return;
	event.cancel = true;
	if (!canInteract(player)) return;
	system.run(() => {
		openGemMenu(player);
	});
});

// 1. INSPECT / PICKUP MECHANIC: Interact (adjust display) or Crouch + Interact (pick up)
world.beforeEvents.playerInteractWithEntity.subscribe((event) => {
	const { player, target } = event;
	if (!target || target.typeId !== ENTITY_ID) return;

	if (!player.isSneaking) {
		if (!canInteract(player)) return;
		event.cancel = true;
		system.run(() => {
			openGemDisplayMenu(player, target);
		});
		return;
	}

	if (!canInteract(player)) return;
	event.cancel = true;

	const variant = target.getComponent("minecraft:variant")?.value ?? 0;
	const clampedVariant = Math.max(0, Math.min(GEM_NAMES.length - 1, variant));
	const gemName = GEM_NAMES[clampedVariant];
	const loc = target.location;
	const dim = target.dimension;

	system.run(() => {
		if (!target.isValid()) return;
		target.remove();
		addOrDropItem(player, createGemItem(clampedVariant), loc);
		dim.playSound("random.pop", loc, { volume: 0.9, pitch: 1.25 });
		player.onScreenDisplay.setActionBar(`§aPicked up §f${gemName}`);
	});
});

// 2. PLACEMENT & CATALOG BLOCK-CLICK: Interact on any Block while holding Catalog or Gem Item
world.beforeEvents.playerInteractWithBlock.subscribe((event) => {
	const { player, itemStack, block, blockFace } = event;
	if (!itemStack) return;

	if (itemStack.typeId === MENU_ITEM_ID) {
		event.cancel = true;
		if (!canInteract(player)) return;
		system.run(() => {
			openGemMenu(player);
		});
		return;
	}

	if (!itemStack.typeId.startsWith(ITEM_PREFIX)) return;

	const suffix = itemStack.typeId.slice(ITEM_PREFIX.length);
	const variant = parseInt(suffix, 10);
	if (Number.isNaN(variant) || variant < 0 || variant >= GEM_NAMES.length) return;

	if (!canInteract(player)) return;
	event.cancel = true;

	const dim = block.dimension;
	const offsets = {
		Up: { x: 0.5, y: 1.0, z: 0.5 },
		Down: { x: 0.5, y: -1.5, z: 0.5 },
		North: { x: 0.5, y: 0.0, z: -0.5 },
		South: { x: 0.5, y: 0.0, z: 1.5 },
		West: { x: -0.5, y: 0.0, z: 0.5 },
		East: { x: 1.5, y: 0.0, z: 0.5 }
	};
	const off = offsets[blockFace] ?? offsets.Up;
	const spawnPos = {
		x: block.location.x + off.x,
		y: block.location.y + off.y,
		z: block.location.z + off.z
	};

	system.run(() => {
		const ent = dim.spawnEntity(ENTITY_ID, spawnPos);
		ent.triggerEvent(`splat:set_variant_${variant}`);
		ent.nameTag = GEM_NAMES[variant];
		ent.setProperty("splat:yaw", computePlayerFacingYaw(player));

		dim.playSound("dig.amethyst_block", spawnPos, { volume: 1.0, pitch: 1.15 });
		player.onScreenDisplay.setActionBar(`§dPlaced §f${GEM_NAMES[variant]}`);

		const gm = player.getGameMode();
		if (gm !== "creative" && gm !== "Creative") {
			const inv = player.getComponent("minecraft:inventory")?.container;
			if (inv) {
				const slot = player.selectedSlotIndex;
				const cur = inv.getItem(slot);
				if (cur && cur.typeId === itemStack.typeId) {
					if (cur.amount > 1) {
						cur.amount -= 1;
						inv.setItem(slot, cur);
					} else {
						inv.setItem(slot, undefined);
					}
				}
			}
		}
	});
});

// 3. COMMAND HANDLER: `/scriptevent <prefix>:menu`, `:spawn <0..N-1>`, `:items`, `:clear`, `:help`
system.afterEvents.scriptEventReceive.subscribe((event) => {
	const id = event.id.toLowerCase();
	const player = event.sourceEntity;
	if (!player) return;

	const msg = (event.message ?? "").trim().toLowerCase();

	if (id === `${CMD_PREFIX}:menu` || id === "gem:menu") {
		openGemMenu(player);
		return;
	}

	if (id === `${CMD_PREFIX}:catalog` || id === "gem:catalog") {
		if (ensureCatalogItem(player)) {
			player.onScreenDisplay.setActionBar(`§bAdded §f${CATALOG_NAME} §bto inventory`);
		} else {
			openGemMenu(player);
		}
		return;
	}

	if (id === `${CMD_PREFIX}:help` || id === "gem:help") {
		printPackHelp(player);
		return;
	}

	if (id === `${CMD_PREFIX}:items` || id === "gem:items") {
		const indices = msg === "all" ? GEM_NAMES.map((_, i) => i) : PRIMARY_INDICES;
		giveGemBatch(player, indices);
		return;
	}

	if (id === `${CMD_PREFIX}:clear` || id === "gem:clear") {
		clearSpawnedGems(player);
		return;
	}

	if (id === `${CMD_PREFIX}:display` || id === "gem:display") {
		applyDisplayCommand(player, msg);
		return;
	}

	if (id === `${CMD_PREFIX}:spawn` || id === "gem:spawn") {
		let variant = 0;
		if (msg.length > 0) {
			if (msg in SLUG_MAP) {
				variant = SLUG_MAP[msg];
			} else {
				const parsed = parseInt(msg, 10);
				if (!Number.isNaN(parsed) && parsed >= 0 && parsed < GEM_NAMES.length) {
					variant = parsed;
				} else {
					player.sendMessage(`§cUnknown gem '${msg}'. Use 0..${GEM_NAMES.length - 1}:`);
					printPackHelp(player);
					return;
				}
			}
		}

		const dim = player.dimension;
		const view = player.getViewDirection();
		const horizLen = Math.hypot(view.x, view.z) || 1.0;
		const spawnPos = {
			x: Math.floor(player.location.x + (view.x / horizLen) * 3.0) + 0.5,
			y: Math.floor(player.location.y),
			z: Math.floor(player.location.z + (view.z / horizLen) * 3.0) + 0.5
		};

		const ent = dim.spawnEntity(ENTITY_ID, spawnPos);
		ent.triggerEvent(`splat:set_variant_${variant}`);
		ent.nameTag = GEM_NAMES[variant];
		ent.setProperty("splat:yaw", computePlayerFacingYaw(player));

		dim.playSound("block.amethyst_block.chime", spawnPos, { volume: 1.0, pitch: 1.1 });
		player.onScreenDisplay.setActionBar(`§aSpawned §f${GEM_NAMES[variant]}`);
	}
});
