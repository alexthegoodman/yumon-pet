// Extra procedural 3D asset recipes expanding all 12 categories (furniture, prop, vehicle,
// instrument, character, creature, enemy, weapon, building, nature, machine, item).
// Imported by scripts/gherkin/asset_3d.mjs.

export function buildExtraRecipes({
  kit, u, r2, int, pick, chance,
  wood, painted, metal, plastic, glow, glass, stone, mats,
  sinD, cosD,
}) {
  const fabric = () => [pick(["matte", "satin"]), pick(["crimson", "navy", "forest", "cream", "charcoal", "teal", "amber", "purple", "sand", "rose"])];
  const organic = () => [pick(["matte", "satin"]), pick(["green", "forest", "brown", "tan", "sand", "orange", "red", "yellow", "teal", "violet"])];

  /** Shared humanoid base: legs, torso, arms, head. Returns { k, hipY, torsoH, shoulderY, headY, W }. */
  function humanoid(opts = {}) {
    const k = kit();
    const legH = u(0.8, 1.05), legW = u(0.16, 0.22, 0.02);
    const torsoH = u(0.75, 0.95), W = u(0.5, 0.7), D = u(0.28, 0.38, 0.02);
    const hipX = W * 0.28;
    k.add("foot", "box", [legW * 1.1, 0.1, legW * 1.6], opts.bootSlot ?? "trim", [hipX, 0.05, 0.05], { mirror: ["x"] });
    k.add("leg", opts.legPrim ?? "cylinder", [legW, legH, legW], opts.legSlot ?? "secondary", [hipX, 0.1 + legH / 2, 0], { mirror: ["x"] });
    const torsoY = 0.1 + legH + torsoH / 2;
    k.add("torso", opts.torsoPrim ?? "box", [W, torsoH, D], "primary", [0, torsoY, 0], { bevel: 0.03 });
    const armL = u(0.65, 0.85), armT = u(0.13, 0.18, 0.01);
    const shoulderY = 0.1 + legH + torsoH - 0.1;
    k.add("arm", opts.armPrim ?? "capsule", [armT, armL, armT], opts.armSlot ?? "secondary", [W / 2 + armT * 0.65, shoulderY - armL * 0.4, 0], { mirror: ["x"], turn: [["z", -int(4, 12)]] });
    const headS = u(0.34, 0.44, 0.02);
    const headY = 0.1 + legH + torsoH + headS * 0.55;
    k.add("head", opts.headPrim ?? "sphere", [headS, headS, headS], opts.headSlot ?? "accent", [0, headY, 0]);
    return { k, legH, torsoH, torsoY, shoulderY, headY, headS, W, D };
  }

  /** Shared quadruped base: 4 legs, body, neck, head, tail. */
  function quadruped(opts = {}) {
    const k = kit();
    const L = opts.L ?? u(1.2, 1.8), W = opts.W ?? u(0.55, 0.8), H = opts.H ?? u(0.5, 0.75);
    const legH = opts.legH ?? u(0.5, 0.8), lt = opts.lt ?? u(0.12, 0.18, 0.02);
    const bodyY = legH + H / 2;
    k.add("leg", opts.legPrim ?? "cylinder", [lt, legH, lt], "primary", [W * 0.34, legH / 2, L * 0.34], { mirror: ["x", "z"] });
    k.add("body", opts.bodyPrim ?? "box", [W, H, L], "primary", [0, bodyY, 0], { bevel: 0.04 });
    const headS = opts.headS ?? u(0.34, 0.48, 0.02);
    const headY = bodyY + H * 0.35, headZ = L / 2 + headS * 0.45;
    k.add("head", opts.headPrim ?? "sphere", [headS, headS, headS * 1.15], "secondary", [0, headY, headZ]);
    k.add("tail", "cylinder", [0.07, u(0.4, 0.7), 0.07], "secondary", [0, bodyY + H * 0.2, -L / 2 - 0.15], { turn: [["x", -int(35, 65)]] });
    return { k, L, W, H, legH, bodyY, headS, headY, headZ };
  }

  return {
    // ---------- furniture (additions) ----------
    sofa() {
      const k = kit();
      const W = u(2.4, 3.2), D = u(1.0, 1.25), seatH = u(0.45, 0.58), legH = u(0.14, 0.22, 0.02);
      k.add("leg", "cylinder", [0.08, legH, 0.08], "trim", [W / 2 - 0.12, legH / 2, D / 2 - 0.12], { mirror: ["x", "z"] });
      k.add("base", "box", [W, 0.18, D], "primary", [0, legH + 0.09, 0], { bevel: 0.02 });
      const n = pick([2, 3]), cw = r2((W - 0.36) / n);
      k.add("cushion", "box", [cw - 0.02, 0.18, D * 0.85], "secondary", [-(W - 0.36) / 2 + cw / 2, legH + 0.27, 0.04], { linear: { count: n, axis: "x", step: cw }, bevel: 0.03 });
      k.add("backrest", "box", [W, seatH + 0.3, 0.2], "primary", [0, legH + 0.18 + (seatH + 0.3) / 2, -(D / 2 - 0.1)], { bevel: 0.03 });
      k.add("armrest", "box", [0.18, 0.45, D], "primary", [W / 2 - 0.09, legH + 0.18 + 0.225, 0], { mirror: ["x"], bevel: 0.03 });
      return { materials: mats(fabric(), fabric(), wood()), parts: k.parts };
    },
    bed() {
      const k = kit();
      const W = u(2.0, 2.6), L = u(2.6, 3.1), legH = u(0.18, 0.28, 0.02), frameH = 0.2;
      k.add("leg", "box", [0.1, legH, 0.1], "primary", [W / 2 - 0.1, legH / 2, L / 2 - 0.1], { mirror: ["x", "z"] });
      k.add("frame", "box", [W, frameH, L], "primary", [0, legH + frameH / 2, 0]);
      const mh = u(0.24, 0.34, 0.02);
      k.add("mattress", "box", [W - 0.1, mh, L - 0.1], "secondary", [0, legH + frameH + mh / 2, 0], { bevel: 0.03 });
      k.add("headboard", "box", [W, u(0.9, 1.3), 0.12], "primary", [0, legH + 0.65, -(L / 2 - 0.06)], { bevel: 0.02 });
      k.add("pillow", "box", [W * 0.36, 0.14, 0.45], "accent", [W * 0.22, legH + frameH + mh + 0.07, -(L / 2 - 0.45)], { mirror: ["x"], bevel: 0.03 });
      if (chance(0.7)) k.add("blanket", "box", [W - 0.06, 0.06, L * 0.55], "trim", [0, legH + frameH + mh + 0.03, L * 0.18]);
      return { materials: mats(wood(), ["matte", "white"], fabric(), fabric()), parts: k.parts };
    },
    wardrobe() {
      const k = kit();
      const W = u(1.6, 2.2), H = u(2.6, 3.4), D = u(0.8, 1.1);
      k.add("cabinet", "box", [W, H, D], "primary", [0, H / 2, 0], { bevel: 0.02 });
      k.add("door", "box", [W * 0.46, H - 0.2, 0.05], "secondary", [W * 0.24, H / 2, D / 2 + 0.025], { mirror: ["x"] });
      k.add("handle", "cylinder", [0.03, 0.22, 0.03], "accent", [0.09, H * 0.52, D / 2 + 0.07], { mirror: ["x"] });
      k.add("crown", "box", [W + 0.12, 0.12, D + 0.1], "primary", [0, H + 0.06, 0]);
      if (chance(0.5)) {
        k.lift(0.12, []);
        k.add("foot", "box", [0.14, 0.12, 0.14], "primary", [W / 2 - 0.12, 0.06, D / 2 - 0.12], { mirror: ["x", "z"] });
      }
      return { materials: mats(wood(), wood(), metal()), parts: k.parts };
    },

    // ---------- prop (additions) ----------
    "wooden barrel"() {
      const k = kit();
      const H = u(1.1, 1.5), D = u(0.8, 1.1);
      k.add("body", "cylinder", [D, H, D], "primary", [0, H / 2, 0], { bevel: 0.04 });
      k.add("hoop", "torus", [D * 1.03, 0.06, D * 1.03], "secondary", [0, H * 0.2, 0], { turn: [["x", 90]] });
      k.add("upper hoop", "torus", [D * 1.03, 0.06, D * 1.03], "secondary", [0, H * 0.8, 0], { turn: [["x", 90]] });
      k.add("lid", "cylinder", [D * 0.9, 0.05, D * 0.9], "primary", [0, H + 0.025, 0]);
      if (chance(0.5)) k.add("bung", "cylinder", [0.08, 0.06, 0.08], "accent", [0, H * 0.5, D / 2 + 0.02], { turn: [["x", 90]] });
      return { materials: mats(wood(), metal(), wood()), parts: k.parts };
    },
    anvil() {
      const k = kit();
      const W = u(1.4, 1.9), D = u(0.55, 0.75);
      k.add("base", "box", [W * 0.8, 0.18, D * 1.15], "primary", [0, 0.09, 0], { bevel: 0.02 });
      k.add("waist", "box", [W * 0.45, 0.4, D * 0.7], "primary", [0, 0.38, 0]);
      k.add("face", "box", [W * 0.85, 0.26, D], "secondary", [0, 0.71, 0], { bevel: 0.02 });
      k.add("horn", "cone", [D * 0.45, W * 0.55, D * 0.45], "secondary", [W * 0.65, 0.71, 0], { turn: [["z", -90]] });
      k.add("heel", "box", [W * 0.3, 0.18, D * 0.85], "secondary", [-W * 0.52, 0.74, 0]);
      return { materials: mats(metal(), metal()), parts: k.parts };
    },
    "table globe"() {
      const k = kit();
      const bd = u(0.45, 0.65), sd = u(0.75, 1.0);
      k.add("base", "cylinder", [bd, 0.08, bd], "primary", [0, 0.04, 0]);
      k.add("stem", "cylinder", [0.06, 0.3, 0.06], "secondary", [0, 0.23, 0]);
      k.add("meridian", "torus", [sd * 1.12, 0.05, sd * 1.12], "secondary", [0, 0.38 + sd / 2, 0]);
      k.add("sphere", "sphere", [sd, sd, sd], "accent", [0, 0.38 + sd / 2, 0]);
      return { materials: mats(wood(), metal(), painted()), parts: k.parts };
    },

    // ---------- vehicle (additions) ----------
    motorcycle() {
      const k = kit();
      const wd = u(0.65, 0.85), wb = u(1.3, 1.7);
      k.add("wheel", "torus", [wd, 0.18, wd], "trim", [0, wd / 2, wb / 2], { turn: [["y", 90]], mirror: ["z"] });
      k.add("frame", "box", [0.28, 0.45, wb * 0.75], "primary", [0, wd * 0.65, 0]);
      k.add("tank", "capsule", [0.32, 0.55, 0.32], "secondary", [0, wd * 0.95, 0.15], { turn: [["x", 90]] });
      k.add("seat", "box", [0.3, 0.14, 0.55], "trim", [0, wd * 0.88, -0.35], { bevel: 0.03 });
      k.add("fork", "cylinder", [0.06, wd * 0.9, 0.06], "accent", [0.12, wd * 0.72, wb * 0.38], { turn: [["x", -25]], mirror: ["x"] });
      k.add("handlebar", "cylinder", [0.04, 0.75, 0.04], "accent", [0, wd * 1.15, wb * 0.3], { turn: [["z", 90]] });
      k.add("headlight", "sphere", [0.16, 0.16, 0.14], "detail", [0, wd * 0.95, wb * 0.48]);
      return { materials: mats(metal(), painted(), metal(), ["matte", "black"], glow()), parts: k.parts };
    },
    helicopter() {
      const k = kit();
      const L = u(1.8, 2.4), H = u(0.8, 1.1), W = u(0.8, 1.1);
      k.add("skid", "cylinder", [0.06, L * 0.9, 0.06], "trim", [W * 0.45, 0.06, 0], { turn: [["x", 90]], mirror: ["x"] });
      k.add("cabin", "capsule", [W, L * 0.65, H], "primary", [0, H * 0.6 + 0.15, 0.2], { turn: [["x", 90]] });
      k.add("windshield", "sphere", [W * 0.85, H * 0.55, L * 0.28], "secondary", [0, H * 0.65 + 0.15, L * 0.35]);
      k.add("tail boom", "cylinder", [0.18, L * 0.7, 0.18], "primary", [0, H * 0.65 + 0.15, -L * 0.48], { turn: [["x", 90]], taper: 0.5 });
      k.add("tail fin", "box", [0.06, 0.45, 0.25], "accent", [0, H * 0.85 + 0.2, -L * 0.82]);
      k.add("mast", "cylinder", [0.1, 0.28, 0.1], "trim", [0, H * 1.1 + 0.25, 0.1]);
      k.add("rotor blade", "box", [L * 1.4, 0.04, 0.16], "trim", [0, H * 1.1 + 0.4, 0.1], { turn: [["y", 45]] });
      return { materials: mats(painted(), glass(), painted(), metal()), parts: k.parts };
    },
    "train locomotive"() {
      const k = kit();
      const W = u(1.0, 1.25), L = u(2.8, 3.6);
      k.add("chassis", "box", [W, 0.22, L], "trim", [0, 0.34, 0]);
      k.add("wheel", "cylinder", [0.42, 0.12, 0.42], "trim", [W / 2 + 0.04, 0.21, -L * 0.3], { turn: [["z", 90]], linear: { count: 3, axis: "z", step: r2(L * 0.3) }, mirror: ["x"] });
      k.add("boiler", "cylinder", [W * 0.82, L * 0.62, W * 0.82], "primary", [0, 0.45 + W * 0.41, L * 0.16], { turn: [["x", 90]] });
      k.add("cab", "box", [W, 1.0, L * 0.32], "secondary", [0, 0.95, -L * 0.32]);
      k.add("roof", "box", [W + 0.12, 0.1, L * 0.38], "accent", [0, 1.5, -L * 0.32]);
      k.add("smokestack", "cylinder", [0.22, 0.45, 0.22], "trim", [0, 0.45 + W * 0.82 + 0.2, L * 0.34], { taper: 1.3 });
      k.add("cowcatcher", "cone", [W * 0.8, 0.4, W * 0.5], "accent", [0, 0.22, L * 0.55], { turn: [["x", 90]] });
      return { materials: mats(painted(), painted(), metal(), ["matte", "charcoal"]), parts: k.parts };
    },

    // ---------- instrument (additions) ----------
    "electric guitar"() {
      const k = kit();
      const W = u(0.9, 1.15), H = u(1.1, 1.35), T = 0.12;
      k.add("body", "box", [W, H, T], "primary", [0, H / 2, 0], { bevel: 0.04 });
      k.add("pickguard", "box", [W * 0.55, H * 0.55, 0.02], "secondary", [W * 0.1, H * 0.45, T / 2 + 0.01]);
      k.add("pickup", "box", [0.28, 0.09, 0.04], "accent", [0, H * 0.42, T / 2 + 0.02], { linear: { count: 2, axis: "y", step: 0.22 } });
      k.add("bridge", "box", [0.32, 0.1, 0.04], "accent", [0, H * 0.22, T / 2 + 0.02]);
      k.add("neck", "box", [0.16, 1.3, 0.08], "trim", [0, H + 0.65, 0]);
      k.add("headstock", "box", [0.24, 0.38, 0.07], "primary", [0.03, H + 1.48, 0]);
      k.add("tuner", "cylinder", [0.04, 0.08, 0.04], "accent", [-0.12, H + 1.38, 0], { turn: [["z", 90]], linear: { count: 4, axis: "y", step: 0.08 } });
      return { materials: mats(painted(), plastic(), metal(), wood()), parts: k.parts };
    },
    "drum kit"() {
      const k = kit();
      const bd = u(0.95, 1.25);
      k.add("kick drum", "cylinder", [bd, 0.65, bd], "primary", [0, bd / 2, 0], { turn: [["x", 90]] });
      k.add("snare", "cylinder", [0.45, 0.2, 0.45], "secondary", [-0.6, 0.85, -0.3]);
      k.add("snare stand", "cylinder", [0.05, 0.75, 0.05], "accent", [-0.6, 0.375, -0.3]);
      k.add("tom", "cylinder", [0.38, 0.28, 0.38], "primary", [-0.24, bd + 0.18, 0], { turn: [["x", 25]], mirror: ["x"] });
      k.add("cymbal stand", "cylinder", [0.04, 1.25, 0.04], "accent", [0.75, 0.625, -0.15], { mirror: ["x"] });
      k.add("cymbal", "cylinder", [0.65, 0.02, 0.65], "trim", [0.75, 1.26, -0.15], { turn: [["z", -12]], mirror: ["x"] });
      return { materials: mats(painted(), ["metallic", "silver"], metal(), ["metallic", "gold"]), parts: k.parts };
    },
    turntable() {
      const k = kit();
      const W = u(1.4, 1.8), D = u(1.1, 1.4), H = u(0.16, 0.24, 0.02);
      k.add("plinth", "box", [W, H, D], "primary", [0, H / 2, 0], { bevel: 0.02 });
      k.add("platter", "cylinder", [D * 0.76, 0.05, D * 0.76], "secondary", [-W * 0.14, H + 0.025, 0]);
      k.add("record", "cylinder", [D * 0.72, 0.02, D * 0.72], "trim", [-W * 0.14, H + 0.06, 0]);
      k.add("spindle", "cylinder", [0.03, 0.08, 0.03], "secondary", [-W * 0.14, H + 0.09, 0]);
      k.add("tonearm base", "cylinder", [0.16, 0.08, 0.16], "secondary", [W * 0.36, H + 0.04, -D * 0.3]);
      k.add("tonearm", "cylinder", [0.03, D * 0.62, 0.03], "secondary", [W * 0.26, H + 0.09, 0], { turn: [["x", 90], ["z", -15]] });
      k.add("fader", "box", [0.08, 0.04, 0.22], "accent", [W * 0.38, H + 0.02, D * 0.26]);
      return { materials: mats(wood(), metal(), ["matte", "black"], painted()), parts: k.parts };
    },

    // ---------- character (8 train + 2 test) ----------
    knight() {
      const { k, shoulderY, headY, headS, W, D } = humanoid({ torsoPrim: "box" });
      k.add("pauldron", "sphere", [0.24, 0.2, 0.24], "accent", [W / 2 + 0.08, shoulderY, 0], { mirror: ["x"] });
      k.add("visor", "box", [headS * 0.8, headS * 0.25, headS * 0.4], "trim", [0, headY + 0.02, headS * 0.42]);
      k.add("plume", "box", [0.08, 0.26, 0.32], "detail", [0, headY + headS * 0.6, -0.04]);
      k.add("cape", "box", [W * 0.9, 1.1, 0.05], "detail", [0, shoulderY - 0.5, -D / 2 - 0.04], { turn: [["x", 8]] });
      return { materials: mats(metal(), metal(), ["metallic", "silver"], ["matte", "charcoal"], fabric()), parts: k.parts };
    },
    robot() {
      const { k, shoulderY, headY, headS, W } = humanoid({ legPrim: "box", armPrim: "box", headPrim: "box" });
      k.add("antenna", "cylinder", [0.03, 0.28, 0.03], "trim", [0, headY + headS * 0.5 + 0.14, 0]);
      k.add("visor", "box", [headS * 0.78, headS * 0.25, 0.05], "detail", [0, headY + 0.03, headS * 0.5]);
      k.add("chest core", "cylinder", [0.16, 0.06, 0.16], "detail", [0, shoulderY - 0.2, W * 0.28], { turn: [["x", 90]] });
      return { materials: mats(metal(), plastic(), metal(), metal(), glow()), parts: k.parts };
    },
    wizard() {
      const k = kit();
      const robeH = u(1.3, 1.6), W = u(0.65, 0.85);
      k.add("robe", "cone", [W, robeH, W], "primary", [0, robeH / 2, 0]);
      k.add("arm", "capsule", [0.14, 0.65, 0.14], "primary", [W * 0.45, robeH * 0.72, 0], { mirror: ["x"], turn: [["z", -18]] });
      const headS = 0.38;
      k.add("head", "sphere", [headS, headS, headS], "secondary", [0, robeH + headS * 0.4, 0]);
      k.add("beard", "cone", [0.24, 0.38, 0.18], "trim", [0, robeH + 0.02, headS * 0.42], { turn: [["x", 180]] });
      k.add("hat brim", "cylinder", [0.75, 0.05, 0.75], "accent", [0, robeH + headS * 0.82, 0]);
      k.add("hat cone", "cone", [0.42, 0.58, 0.42], "accent", [0, robeH + headS * 0.82 + 0.29, 0]);
      return { materials: mats(fabric(), ["matte", "sand"], fabric(), ["matte", "white"]), parts: k.parts };
    },
    astronaut() {
      const { k, torsoY, headY, headS, W, D } = humanoid({ headPrim: "sphere" });
      k.add("backpack", "box", [W * 0.75, 0.65, 0.26], "secondary", [0, torsoY + 0.05, -D / 2 - 0.13], { bevel: 0.03 });
      k.add("visor", "sphere", [headS * 0.85, headS * 0.65, headS * 0.55], "trim", [0, headY, headS * 0.32]);
      k.add("belt", "box", [W + 0.04, 0.1, D + 0.04], "accent", [0, torsoY - 0.32, 0]);
      return { materials: mats(["satin", "white"], ["matte", "grey"], painted(), ["metallic", "gold"]), parts: k.parts };
    },
    pirate() {
      const { k, torsoY, headY, headS, W, D } = humanoid();
      k.add("sash", "box", [W + 0.04, 0.14, D + 0.04], "accent", [0, torsoY - 0.28, 0]);
      k.add("hat", "box", [headS * 1.6, 0.22, headS * 1.1], "trim", [0, headY + headS * 0.55, 0]);
      k.add("eyepatch", "box", [0.09, 0.08, 0.04], "trim", [0.08, headY + 0.04, headS * 0.48]);
      return { materials: mats(fabric(), ["matte", "sand"], fabric(), ["matte", "black"]), parts: k.parts };
    },
    ninja() {
      const { k, torsoY, headY, headS, W, D } = humanoid();
      k.add("mask", "box", [headS * 0.88, headS * 0.45, headS * 0.88], "primary", [0, headY - 0.06, 0.03]);
      k.add("headband", "cylinder", [headS * 1.05, 0.08, headS * 1.05], "accent", [0, headY + 0.08, 0]);
      k.add("scabbard", "cylinder", [0.05, 0.85, 0.05], "trim", [0, torsoY + 0.1, -D / 2 - 0.05], { turn: [["z", 35]] });
      return { materials: mats(["matte", "charcoal"], ["matte", "black"], ["matte", "crimson"], metal()), parts: k.parts };
    },
    farmer() {
      const { k, torsoY, headY, headS, W, D } = humanoid();
      k.add("overalls", "box", [W + 0.02, 0.45, D + 0.02], "secondary", [0, torsoY - 0.15, 0]);
      k.add("hat brim", "cylinder", [headS * 2.1, 0.04, headS * 2.1], "trim", [0, headY + headS * 0.45, 0]);
      k.add("hat crown", "cylinder", [headS * 1.05, 0.22, headS * 1.05], "trim", [0, headY + headS * 0.58, 0]);
      return { materials: mats(fabric(), ["matte", "navy"], ["matte", "sand"], ["matte", "tan"]), parts: k.parts };
    },
    mage() {
      const { k, shoulderY, headY, headS, W } = humanoid();
      k.add("mantle", "cone", [W * 1.25, 0.35, W * 1.25], "accent", [0, shoulderY, 0]);
      k.add("hood", "cone", [headS * 1.3, headS * 1.4, headS * 1.3], "primary", [0, headY + 0.12, -0.04]);
      k.add("orb", "sphere", [0.16, 0.16, 0.16], "detail", [W / 2 + 0.25, shoulderY - 0.25, 0.25]);
      return { materials: mats(fabric(), ["matte", "sand"], fabric(), glow()), parts: k.parts };
    },
    ranger() {
      const { k, torsoY, headY, headS, W, D } = humanoid();
      k.add("hood", "cone", [headS * 1.25, headS * 1.3, headS * 1.25], "primary", [0, headY + 0.1, -0.03]);
      k.add("quiver", "cylinder", [0.1, 0.55, 0.1], "trim", [-0.12, torsoY + 0.1, -D / 2 - 0.08], { turn: [["z", -20]] });
      k.add("belt", "box", [W + 0.04, 0.1, D + 0.04], "trim", [0, torsoY - 0.3, 0]);
      return { materials: mats(["matte", "forest"], ["matte", "sand"], wood(), wood()), parts: k.parts };
    },
    "mech pilot"() {
      const { k, torsoY, headY, headS, W, D } = humanoid({ armPrim: "box" });
      k.add("chest rig", "box", [W * 0.9, 0.45, D + 0.1], "accent", [0, torsoY + 0.1, 0.03]);
      k.add("helmet", "sphere", [headS * 1.15, headS * 1.1, headS * 1.15], "primary", [0, headY, 0]);
      k.add("visor", "box", [headS * 0.85, headS * 0.3, 0.06], "detail", [0, headY + 0.03, headS * 0.55]);
      return { materials: mats(painted(), ["matte", "charcoal"], metal(), glow()), parts: k.parts };
    },

    // ---------- creature (8 train + 2 test) ----------
    cat() {
      const { k, headS, headY, headZ } = quadruped({ L: u(0.9, 1.2), W: u(0.4, 0.5), H: u(0.38, 0.46), legH: u(0.4, 0.55) });
      k.add("ear", "cone", [0.11, 0.18, 0.11], "secondary", [headS * 0.32, headY + headS * 0.52, headZ]);
      k.get("ear").mirror = ["x"];
      k.add("snout", "sphere", [0.14, 0.11, 0.12], "accent", [0, headY - 0.05, headZ + headS * 0.5]);
      return { materials: mats(organic(), organic(), ["matte", "white"]), parts: k.parts };
    },
    wolf() {
      const { k, headS, headY, headZ } = quadruped({ L: u(1.3, 1.6), W: u(0.55, 0.7), H: u(0.55, 0.68), legH: u(0.55, 0.75) });
      k.add("ear", "cone", [0.12, 0.22, 0.12], "secondary", [headS * 0.32, headY + headS * 0.55, headZ - 0.05], { mirror: ["x"] });
      k.add("snout", "box", [0.18, 0.16, 0.32], "secondary", [0, headY - 0.06, headZ + headS * 0.65]);
      return { materials: mats(["matte", "grey"], ["matte", "charcoal"]), parts: k.parts };
    },
    dragon() {
      const { k, bodyY, H, L, W, headS, headY, headZ } = quadruped({ L: u(1.6, 2.1), W: u(0.7, 0.9), H: u(0.65, 0.85), legH: u(0.55, 0.75) });
      k.add("wing", "box", [1.1, 0.05, 0.65], "accent", [W / 2 + 0.5, bodyY + H * 0.45, 0.1], { mirror: ["x"], turn: [["z", 22]] });
      k.add("horn", "cone", [0.09, 0.32, 0.09], "trim", [headS * 0.32, headY + headS * 0.55, headZ - 0.08], { mirror: ["x"], turn: [["x", -25]] });
      k.add("crest", "cone", [0.08, 0.22, 0.18], "accent", [0, bodyY + H * 0.6, -L * 0.2], { linear: { count: 3, axis: "z", step: 0.3 } });
      return { materials: mats(organic(), organic(), ["matte", "amber"], ["matte", "ivory"]), parts: k.parts };
    },
    owl() {
      const k = kit();
      const H = u(0.7, 0.95), W = u(0.5, 0.65);
      k.add("foot", "box", [0.14, 0.06, 0.22], "trim", [0.14, 0.03, 0.06], { mirror: ["x"] });
      k.add("body", "capsule", [W, H, W * 0.9], "primary", [0, 0.06 + H / 2, 0]);
      k.add("wing", "box", [0.08, H * 0.65, W * 0.7], "secondary", [W / 2 + 0.03, 0.06 + H * 0.48, 0], { mirror: ["x"], turn: [["z", -8]] });
      k.add("eye", "sphere", [0.15, 0.15, 0.08], "accent", [0.13, 0.06 + H * 0.78, W * 0.42], { mirror: ["x"] });
      k.add("beak", "cone", [0.1, 0.14, 0.1], "trim", [0, 0.06 + H * 0.68, W * 0.5], { turn: [["x", 90]] });
      return { materials: mats(["matte", "brown"], ["matte", "tan"], ["glossy", "amber"], ["matte", "orange"]), parts: k.parts };
    },
    frog() {
      const k = kit();
      const W = u(0.6, 0.8), H = u(0.35, 0.48), L = u(0.65, 0.85);
      k.add("body", "sphere", [W, H, L], "primary", [0, H * 0.6, 0]);
      k.add("hind leg", "capsule", [0.16, 0.4, 0.22], "secondary", [W * 0.48, 0.2, -L * 0.15], { mirror: ["x"], turn: [["x", 45]] });
      k.add("front leg", "cylinder", [0.1, 0.28, 0.1], "secondary", [W * 0.36, 0.14, L * 0.32], { mirror: ["x"] });
      k.add("eye", "sphere", [0.16, 0.16, 0.16], "accent", [W * 0.25, H * 1.05, L * 0.25], { mirror: ["x"] });
      return { materials: mats(["satin", "green"], ["matte", "lime"], ["glossy", "yellow"]), parts: k.parts };
    },
    turtle() {
      const k = kit();
      const W = u(0.8, 1.1), L = u(0.95, 1.3), H = u(0.45, 0.6);
      k.add("leg", "cylinder", [0.15, 0.24, 0.15], "secondary", [W * 0.38, 0.12, L * 0.3], { mirror: ["x", "z"] });
      k.add("shell", "sphere", [W, H, L], "primary", [0, 0.18 + H * 0.4, 0]);
      k.add("rim", "torus", [W * 0.95, 0.1, L * 0.95], "trim", [0, 0.22, 0], { turn: [["x", 90]] });
      k.add("head", "sphere", [0.24, 0.22, 0.3], "secondary", [0, 0.28, L * 0.56]);
      return { materials: mats(["matte", "forest"], ["matte", "green"], ["matte", "tan"]), parts: k.parts };
    },
    bear() {
      const { k, headS, headY, headZ } = quadruped({ L: u(1.4, 1.8), W: u(0.75, 0.95), H: u(0.7, 0.9), legH: u(0.45, 0.6), lt: 0.22 });
      k.add("ear", "sphere", [0.14, 0.14, 0.08], "secondary", [headS * 0.38, headY + headS * 0.45, headZ], { mirror: ["x"] });
      k.add("snout", "box", [0.2, 0.18, 0.24], "accent", [0, headY - 0.06, headZ + headS * 0.55]);
      return { materials: mats(["matte", "brown"], ["matte", "walnut"], ["matte", "tan"]), parts: k.parts };
    },
    deer() {
      const { k, headS, headY, headZ } = quadruped({ L: u(1.3, 1.6), W: u(0.48, 0.6), H: u(0.5, 0.65), legH: u(0.7, 0.95), lt: 0.1 });
      k.add("antler", "cylinder", [0.04, 0.45, 0.04], "trim", [headS * 0.35, headY + headS * 0.65, headZ], { mirror: ["x"], turn: [["z", -22]] });
      return { materials: mats(["matte", "tan"], ["matte", "brown"], ["matte", "ivory"]), parts: k.parts };
    },
    fox() {
      const { k, headS, headY, headZ } = quadruped({ L: u(1.1, 1.4), W: u(0.42, 0.55), H: u(0.42, 0.55), legH: u(0.45, 0.6) });
      k.add("ear", "cone", [0.12, 0.22, 0.1], "secondary", [headS * 0.32, headY + headS * 0.55, headZ], { mirror: ["x"] });
      k.add("snout", "cone", [0.16, 0.28, 0.16], "accent", [0, headY - 0.05, headZ + headS * 0.6], { turn: [["x", 90]] });
      return { materials: mats(["matte", "orange"], ["matte", "charcoal"], ["matte", "white"]), parts: k.parts };
    },
    penguin() {
      const k = kit();
      const H = u(0.85, 1.15), W = u(0.5, 0.65);
      k.add("foot", "box", [0.16, 0.05, 0.24], "trim", [0.14, 0.025, 0.08], { mirror: ["x"] });
      k.add("body", "capsule", [W, H, W * 0.9], "primary", [0, 0.05 + H / 2, 0]);
      k.add("belly", "sphere", [W * 0.72, H * 0.68, 0.12], "secondary", [0, 0.05 + H * 0.45, W * 0.4]);
      k.add("flipper", "box", [0.06, H * 0.48, 0.22], "primary", [W / 2 + 0.03, 0.05 + H * 0.48, 0], { mirror: ["x"], turn: [["z", -14]] });
      k.add("beak", "cone", [0.1, 0.16, 0.1], "trim", [0, 0.05 + H * 0.78, W * 0.48], { turn: [["x", 90]] });
      return { materials: mats(["matte", "charcoal"], ["matte", "white"], ["matte", "orange"]), parts: k.parts };
    },

    // ---------- enemy (8 train + 2 test) ----------
    slime() {
      const k = kit();
      const W = u(0.8, 1.2), H = u(0.65, 0.95);
      k.add("body", "sphere", [W, H, W], "primary", [0, H * 0.48, 0]);
      k.add("core", "sphere", [W * 0.45, H * 0.45, W * 0.45], "secondary", [0, H * 0.45, 0]);
      k.add("eye", "sphere", [0.12, 0.14, 0.08], "accent", [W * 0.2, H * 0.56, W * 0.45], { mirror: ["x"] });
      return { materials: mats(["glassy", "lime"], glow(), ["glossy", "black"]), parts: k.parts };
    },
    skeleton() {
      const { k, torsoY, headY, headS, W, D } = humanoid({ legPrim: "cylinder", armPrim: "cylinder", torsoPrim: "box" });
      k.add("rib", "box", [W * 0.95, 0.07, D + 0.04], "primary", [0, torsoY - 0.18, 0], { linear: { count: 3, axis: "y", step: 0.18 } });
      k.add("eye socket", "sphere", [0.09, 0.09, 0.05], "detail", [0.09, headY + 0.02, headS * 0.46], { mirror: ["x"] });
      return { materials: mats(["matte", "ivory"], ["matte", "ivory"], ["matte", "sand"], glow()), parts: k.parts };
    },
    "stone golem"() {
      const { k, shoulderY, headY, headS, W, D } = humanoid({ legPrim: "box", armPrim: "box", headPrim: "box", torsoPrim: "box" });
      k.add("shoulder slab", "box", [0.38, 0.32, D * 1.1], "secondary", [W / 2 + 0.16, shoulderY + 0.08, 0], { mirror: ["x"] });
      k.add("rune", "box", [0.18, 0.18, 0.04], "detail", [0, shoulderY - 0.2, D / 2 + 0.02]);
      k.add("eye", "sphere", [0.08, 0.08, 0.05], "detail", [0.1, headY + 0.02, headS * 0.5], { mirror: ["x"] });
      return { materials: mats(stone(), stone(), stone(), glow()), parts: k.parts };
    },
    "sentry turret"() {
      const k = kit();
      const H = u(0.9, 1.3);
      k.add("leg", "cylinder", [0.09, H * 0.7, 0.09], "secondary", [0.4, H * 0.35, 0], { radial: 3, turn: [["z", 18]] });
      k.add("hub", "cylinder", [0.42, 0.24, 0.42], "primary", [0, H * 0.7, 0]);
      k.add("head", "box", [0.45, 0.35, 0.55], "primary", [0, H * 0.98, 0]);
      k.add("barrel", "cylinder", [0.09, 0.65, 0.09], "secondary", [0.12, H * 0.98, 0.45], { turn: [["x", 90]], mirror: ["x"] });
      k.add("sensor", "sphere", [0.12, 0.12, 0.08], "accent", [0, H * 1.05, 0.28]);
      return { materials: mats(metal(), ["matte", "charcoal"], glow()), parts: k.parts };
    },
    "shadow imp"() {
      const { k, shoulderY, headY, headS, W } = humanoid();
      k.add("horn", "cone", [0.08, 0.28, 0.08], "accent", [headS * 0.3, headY + headS * 0.52, 0], { mirror: ["x"], turn: [["z", -18]] });
      k.add("wing", "box", [0.55, 0.04, 0.35], "secondary", [W / 2 + 0.24, shoulderY, -0.15], { mirror: ["x"], turn: [["z", 20]] });
      return { materials: mats(["matte", "charcoal"], ["matte", "purple"], glow()), parts: k.parts };
    },
    "mimic chest"() {
      const k = kit();
      const W = u(1.2, 1.5), D = u(0.8, 1.0), H = u(0.6, 0.8);
      k.add("body", "box", [W, H, D], "primary", [0, H / 2, 0]);
      k.add("lid", "box", [W, H * 0.45, D], "primary", [0, H + H * 0.2, -0.08], { turn: [["x", -25]] });
      k.add("tooth", "cone", [0.08, 0.18, 0.08], "accent", [-W * 0.36, H + 0.06, D / 2 - 0.04], { linear: { count: 4, axis: "x", step: r2(W * 0.24) } });
      k.add("eye", "sphere", [0.14, 0.14, 0.1], "detail", [0.22, H + 0.22, D * 0.38], { mirror: ["x"] });
      return { materials: mats(wood(), metal(), ["matte", "ivory"], glow()), parts: k.parts };
    },
    "spider bot"() {
      const k = kit();
      const D = u(0.75, 1.0);
      k.add("chassis", "sphere", [D, D * 0.55, D], "primary", [0, 0.45, 0]);
      k.add("leg", "cylinder", [0.06, 0.7, 0.06], "secondary", [D * 0.65, 0.32, 0], { radial: 6, turn: [["z", 35]] });
      k.add("eye", "sphere", [0.14, 0.14, 0.1], "accent", [0.16, 0.5, D * 0.45], { mirror: ["x"] });
      return { materials: mats(metal(), ["matte", "charcoal"], glow()), parts: k.parts };
    },
    "fire elemental"() {
      const k = kit();
      const W = u(0.65, 0.85), H = u(1.2, 1.6);
      k.add("core", "cone", [W, H, W], "primary", [0, H / 2, 0], { turn: [["x", 180]] });
      k.add("crown", "cone", [W * 0.75, H * 0.5, W * 0.75], "secondary", [0, H * 0.85, 0]);
      k.add("ember", "sphere", [0.16, 0.16, 0.16], "accent", [W * 0.65, H * 0.65, 0], { radial: 4 });
      return { materials: mats(glow(), ["glowing", "amber"], ["glowing", "yellow"]), parts: k.parts };
    },
    "ice wraith"() {
      const k = kit();
      const H = u(1.4, 1.8), W = u(0.6, 0.8);
      k.add("cloak", "cone", [W, H, W], "primary", [0, H / 2, 0]);
      k.add("head", "sphere", [0.34, 0.34, 0.34], "secondary", [0, H * 0.92, 0]);
      k.add("shard", "cone", [0.12, 0.45, 0.12], "accent", [W * 0.65, H * 0.65, 0], { mirror: ["x"], turn: [["z", -20]] });
      return { materials: mats(["glassy", "cyan"], glow(), ["glassy", "sky"]), parts: k.parts };
    },
    "bone knight"() {
      const { k, shoulderY, headY, headS, W, D } = humanoid();
      k.add("pauldron", "box", [0.28, 0.24, 0.28], "accent", [W / 2 + 0.08, shoulderY, 0], { mirror: ["x"] });
      k.add("horn", "cone", [0.08, 0.26, 0.08], "accent", [headS * 0.35, headY + headS * 0.5, 0], { mirror: ["x"] });
      k.add("eye", "sphere", [0.07, 0.07, 0.05], "detail", [0.09, headY + 0.02, headS * 0.48], { mirror: ["x"] });
      return { materials: mats(["matte", "ivory"], ["matte", "charcoal"], metal(), glow()), parts: k.parts };
    },

    // ---------- weapon (8 train + 2 test) ----------
    broadsword() {
      const k = kit();
      const bl = u(1.4, 1.9);
      k.add("pommel", "sphere", [0.14, 0.14, 0.14], "accent", [0, 0.07, 0]);
      k.add("grip", "cylinder", [0.08, 0.36, 0.08], "secondary", [0, 0.32, 0]);
      k.add("guard", "box", [0.58, 0.08, 0.14], "accent", [0, 0.54, 0]);
      k.add("blade", "box", [0.18, bl, 0.04], "primary", [0, 0.58 + bl / 2, 0]);
      k.add("tip", "cone", [0.18, 0.26, 0.04], "primary", [0, 0.58 + bl + 0.13, 0]);
      return { materials: mats(metal(), ["matte", "brown"], ["metallic", "gold"]), parts: k.parts };
    },
    "battle axe"() {
      const k = kit();
      const L = u(1.6, 2.2);
      k.add("shaft", "cylinder", [0.08, L, 0.08], "secondary", [0, L / 2, 0]);
      k.add("collar", "box", [0.2, 0.26, 0.18], "accent", [0, L - 0.26, 0]);
      k.add("blade", "box", [0.42, 0.55, 0.05], "primary", [0.28, L - 0.26, 0], { mirror: ["x"], bevel: 0.02 });
      k.add("spike", "cone", [0.12, 0.28, 0.12], "primary", [0, L + 0.14, 0]);
      return { materials: mats(metal(), wood(), ["metallic", "brass"]), parts: k.parts };
    },
    longbow() {
      const k = kit();
      const H = u(1.8, 2.3);
      k.add("grip", "cylinder", [0.08, 0.32, 0.08], "secondary", [0, H / 2, 0]);
      k.add("upper limb", "box", [0.06, H * 0.45, 0.08], "primary", [0, H * 0.72, -0.14], { turn: [["x", -16]] });
      k.add("lower limb", "box", [0.06, H * 0.45, 0.08], "primary", [0, H * 0.28, -0.14], { turn: [["x", 16]] });
      k.add("string", "cylinder", [0.02, H * 0.92, 0.02], "accent", [0, H / 2, -0.28]);
      return { materials: mats(wood(), ["matte", "brown"], ["matte", "ivory"]), parts: k.parts };
    },
    "magic staff"() {
      const k = kit();
      const H = u(2.0, 2.6);
      k.add("shaft", "cylinder", [0.08, H, 0.08], "primary", [0, H / 2, 0]);
      k.add("prong", "box", [0.06, 0.3, 0.06], "secondary", [0.14, H + 0.12, 0], { radial: 4, turn: [["z", -20]] });
      k.add("orb", "sphere", [0.24, 0.24, 0.24], "accent", [0, H + 0.22, 0]);
      return { materials: mats(wood(), metal(), glow()), parts: k.parts };
    },
    "heater shield"() {
      const k = kit();
      const W = u(0.95, 1.25), H = u(1.2, 1.5);
      k.add("face", "box", [W, H, 0.08], "primary", [0, H / 2, 0], { bevel: 0.03 });
      k.add("rim", "box", [W + 0.08, 0.08, 0.11], "secondary", [0, H - 0.04, 0]);
      k.add("boss", "sphere", [0.24, 0.24, 0.14], "secondary", [0, H * 0.54, 0.06]);
      k.add("handle", "box", [0.08, 0.24, 0.12], "trim", [0, H * 0.52, -0.09]);
      return { materials: mats(painted(), metal(), wood()), parts: k.parts };
    },
    warhammer() {
      const k = kit();
      const L = u(1.6, 2.1);
      k.add("shaft", "cylinder", [0.08, L, 0.08], "secondary", [0, L / 2, 0]);
      k.add("head", "box", [0.68, 0.34, 0.34], "primary", [0, L - 0.16, 0], { bevel: 0.03 });
      k.add("cap", "cylinder", [0.36, 0.08, 0.36], "accent", [0.38, L - 0.16, 0], { turn: [["z", 90]], mirror: ["x"] });
      return { materials: mats(metal(), wood(), ["metallic", "gold"]), parts: k.parts };
    },
    crossbow() {
      const k = kit();
      const L = u(1.1, 1.4), W = u(1.0, 1.3);
      k.add("stock", "box", [0.14, 0.18, L], "primary", [0, 0.18, 0]);
      k.add("prod", "box", [W, 0.06, 0.1], "secondary", [0, 0.24, L * 0.42]);
      k.add("bolt", "cylinder", [0.03, L * 0.6, 0.03], "accent", [0, 0.29, L * 0.2], { turn: [["x", 90]] });
      return { materials: mats(wood(), metal(), metal()), parts: k.parts };
    },
    spear() {
      const k = kit();
      const L = u(2.2, 2.8);
      k.add("shaft", "cylinder", [0.06, L, 0.06], "secondary", [0, L / 2, 0]);
      k.add("collar", "cylinder", [0.09, 0.14, 0.09], "accent", [0, L, 0]);
      k.add("tip", "cone", [0.14, 0.42, 0.06], "primary", [0, L + 0.28, 0]);
      return { materials: mats(metal(), wood(), ["metallic", "brass"]), parts: k.parts };
    },
    katana() {
      const k = kit();
      const bl = u(1.5, 2.0);
      k.add("handle", "cylinder", [0.06, 0.4, 0.06], "secondary", [0, 0.2, 0]);
      k.add("tsuba", "cylinder", [0.2, 0.04, 0.2], "accent", [0, 0.42, 0]);
      k.add("blade", "box", [0.07, bl, 0.03], "primary", [0, 0.44 + bl / 2, 0]);
      return { materials: mats(metal(), ["matte", "navy"], ["metallic", "gold"]), parts: k.parts };
    },
    halberd() {
      const k = kit();
      const L = u(2.1, 2.6);
      k.add("pole", "cylinder", [0.07, L, 0.07], "secondary", [0, L / 2, 0]);
      k.add("blade", "box", [0.38, 0.45, 0.04], "primary", [0.22, L - 0.2, 0]);
      k.add("spike", "cone", [0.1, 0.45, 0.1], "primary", [0, L + 0.22, 0]);
      return { materials: mats(metal(), wood()), parts: k.parts };
    },

    // ---------- building (8 train + 2 test) ----------
    cottage() {
      const k = kit();
      const W = u(1.8, 2.4), D = u(1.6, 2.1), H = u(1.1, 1.4);
      k.add("wall", "box", [W, H, D], "primary", [0, H / 2, 0]);
      k.add("roof", "cone", [W * 1.25, H * 0.75, D * 1.25], "secondary", [0, H + H * 0.375, 0]);
      k.add("door", "box", [0.42, H * 0.62, 0.06], "trim", [0, H * 0.31, D / 2 + 0.02]);
      k.add("window", "box", [0.34, 0.34, 0.05], "accent", [W * 0.32, H * 0.58, D / 2 + 0.02], { mirror: ["x"] });
      k.add("chimney", "box", [0.26, H * 0.65, 0.26], "trim", [-W * 0.28, H + H * 0.45, -D * 0.15]);
      return { materials: mats(stone(), wood(), glow(), wood()), parts: k.parts };
    },
    watchtower() {
      const k = kit();
      const W = u(1.1, 1.4), H = u(2.4, 3.2);
      k.add("tower", "box", [W, H, W], "primary", [0, H / 2, 0]);
      k.add("parapet", "box", [W + 0.22, 0.28, W + 0.22], "secondary", [0, H + 0.14, 0]);
      k.add("roof", "cone", [W * 1.25, 0.85, W * 1.25], "accent", [0, H + 0.7, 0]);
      k.add("door", "box", [0.38, 0.65, 0.06], "trim", [0, 0.325, W / 2 + 0.02]);
      return { materials: mats(stone(), stone(), wood(), wood()), parts: k.parts };
    },
    "stone bridge"() {
      const k = kit();
      const W = u(1.2, 1.6), L = u(2.6, 3.4);
      k.add("pier", "box", [W, 0.7, 0.45], "primary", [0, 0.35, L * 0.36], { mirror: ["z"] });
      k.add("deck", "box", [W, 0.22, L], "secondary", [0, 0.81, 0]);
      k.add("rail", "box", [0.14, 0.38, L], "primary", [W / 2 - 0.07, 1.11, 0], { mirror: ["x"] });
      return { materials: mats(stone(), stone()), parts: k.parts };
    },
    "wishing well"() {
      const k = kit();
      const D = u(1.1, 1.4), H = u(0.6, 0.8);
      k.add("wall", "cylinder", [D, H, D], "primary", [0, H / 2, 0], { hollow: 0.15 });
      k.add("post", "box", [0.12, 1.0, 0.12], "secondary", [D * 0.48, H + 0.5, 0], { mirror: ["x"] });
      k.add("roof", "cone", [D * 1.2, 0.65, D * 1.2], "accent", [0, H + 1.32, 0]);
      k.add("bucket", "cylinder", [0.24, 0.28, 0.24], "secondary", [0, H + 0.2, 0]);
      return { materials: mats(stone(), wood(), wood()), parts: k.parts };
    },
    lighthouse() {
      const k = kit();
      const H = u(2.6, 3.4), D = u(0.95, 1.25);
      k.add("tower", "cylinder", [D, H, D], "primary", [0, H / 2, 0], { taper: 0.6 });
      k.add("gallery", "cylinder", [D * 0.85, 0.12, D * 0.85], "secondary", [0, H + 0.06, 0]);
      k.add("lantern", "cylinder", [D * 0.55, 0.42, D * 0.55], "accent", [0, H + 0.33, 0]);
      k.add("cap", "cone", [D * 0.72, 0.38, D * 0.72], "secondary", [0, H + 0.73, 0]);
      return { materials: mats(["matte", "white"], painted(), glow()), parts: k.parts };
    },
    tent() {
      const k = kit();
      const W = u(1.4, 2.0), L = u(1.8, 2.4), H = u(1.1, 1.5);
      k.add("canopy", "cone", [W, H, L], "primary", [0, H / 2, 0]);
      k.add("pole", "cylinder", [0.06, H + 0.15, 0.06], "secondary", [0, (H + 0.15) / 2, 0]);
      k.add("flap", "box", [W * 0.35, H * 0.6, 0.04], "accent", [0, H * 0.3, L * 0.42]);
      return { materials: mats(fabric(), wood(), fabric()), parts: k.parts };
    },
    shrine() {
      const k = kit();
      const W = u(1.3, 1.7);
      k.add("plinth", "box", [W, 0.24, W], "primary", [0, 0.12, 0]);
      k.add("pillar", "cylinder", [0.14, 1.1, 0.14], "primary", [W * 0.36, 0.79, W * 0.36], { mirror: ["x", "z"] });
      k.add("roof", "cone", [W * 1.25, 0.65, W * 1.25], "secondary", [0, 1.66, 0]);
      k.add("lantern", "sphere", [0.22, 0.22, 0.22], "accent", [0, 0.5, 0]);
      return { materials: mats(stone(), painted(), glow()), parts: k.parts };
    },
    barn() {
      const k = kit();
      const W = u(1.9, 2.5), L = u(2.2, 2.8), H = u(1.2, 1.5);
      k.add("wall", "box", [W, H, L], "primary", [0, H / 2, 0]);
      k.add("roof", "cone", [W * 1.2, H * 0.75, L * 1.15], "secondary", [0, H + H * 0.375, 0]);
      k.add("door", "box", [W * 0.48, H * 0.72, 0.06], "accent", [0, H * 0.36, L / 2 + 0.02]);
      return { materials: mats(["matte", "crimson"], ["matte", "charcoal"], ["matte", "white"]), parts: k.parts };
    },
    gazebo() {
      const k = kit();
      const D = u(1.6, 2.1);
      k.add("deck", "cylinder", [D, 0.16, D], "primary", [0, 0.08, 0]);
      k.add("post", "cylinder", [0.1, 1.2, 0.1], "secondary", [D * 0.42, 0.76, 0], { radial: 6 });
      k.add("roof", "cone", [D * 1.18, 0.7, D * 1.18], "accent", [0, 1.71, 0]);
      return { materials: mats(wood(), ["matte", "white"], painted()), parts: k.parts };
    },
    gatehouse() {
      const k = kit();
      const W = u(1.8, 2.4), H = u(1.8, 2.3), D = u(0.9, 1.2);
      k.add("pillar", "box", [W * 0.28, H, D], "primary", [W * 0.36, H / 2, 0], { mirror: ["x"] });
      k.add("arch", "box", [W, 0.45, D], "primary", [0, H - 0.22, 0]);
      k.add("roof", "box", [W + 0.2, 0.22, D + 0.2], "secondary", [0, H + 0.11, 0]);
      return { materials: mats(stone(), wood()), parts: k.parts };
    },

    // ---------- nature (8 train + 2 test) ----------
    "pine tree"() {
      const k = kit();
      const th = u(0.8, 1.2), D = u(1.1, 1.6);
      k.add("trunk", "cylinder", [0.22, th, 0.22], "primary", [0, th / 2, 0]);
      k.add("tier", "cone", [D, 0.85, D], "secondary", [0, th + 0.2, 0]);
      k.add("upper tier", "cone", [D * 0.74, 0.75, D * 0.74], "secondary", [0, th + 0.68, 0]);
      k.add("top tier", "cone", [D * 0.48, 0.6, D * 0.48], "secondary", [0, th + 1.1, 0]);
      return { materials: mats(wood(), ["matte", "forest"]), parts: k.parts };
    },
    "oak tree"() {
      const k = kit();
      const th = u(1.0, 1.4), cw = u(1.3, 1.8);
      k.add("trunk", "cylinder", [0.3, th, 0.3], "primary", [0, th / 2, 0], { taper: 0.75 });
      k.add("canopy", "sphere", [cw, cw * 0.78, cw], "secondary", [0, th + cw * 0.32, 0]);
      k.add("sub canopy", "sphere", [cw * 0.6, cw * 0.5, cw * 0.6], "secondary", [cw * 0.32, th + cw * 0.22, 0], { mirror: ["x"] });
      return { materials: mats(wood(), ["matte", "green"]), parts: k.parts };
    },
    boulder() {
      const k = kit();
      const W = u(1.1, 1.6), H = u(0.75, 1.1);
      k.add("rock", "sphere", [W, H, W * 0.9], "primary", [0, H * 0.45, 0]);
      k.add("ledge", "box", [W * 0.65, H * 0.45, W * 0.55], "secondary", [W * 0.28, H * 0.24, 0.15], { turn: [["y", 25]] });
      return { materials: mats(stone(), stone()), parts: k.parts };
    },
    "giant mushroom"() {
      const k = kit();
      const sh = u(0.9, 1.3), cd = u(1.1, 1.5);
      k.add("stem", "cylinder", [0.28, sh, 0.28], "primary", [0, sh / 2, 0], { taper: 0.8 });
      k.add("cap", "cone", [cd, 0.55, cd], "secondary", [0, sh + 0.18, 0]);
      k.add("spot", "sphere", [0.16, 0.08, 0.16], "accent", [cd * 0.26, sh + 0.24, 0], { radial: 5 });
      return { materials: mats(["matte", "ivory"], ["matte", "crimson"], ["matte", "white"]), parts: k.parts };
    },
    cactus() {
      const k = kit();
      const H = u(1.4, 2.0), D = u(0.32, 0.44);
      k.add("trunk", "capsule", [D, H, D], "primary", [0, H / 2, 0]);
      k.add("arm", "capsule", [D * 0.7, H * 0.45, D * 0.7], "primary", [D * 1.1, H * 0.58, 0], { mirror: ["x"], turn: [["z", -18]] });
      if (chance(0.6)) k.add("flower", "sphere", [0.18, 0.14, 0.18], "accent", [0, H + 0.06, 0]);
      return { materials: mats(["matte", "green"], ["matte", "green"], ["matte", "pink"]), parts: k.parts };
    },
    "crystal cluster"() {
      const k = kit();
      const H = u(1.2, 1.7);
      k.add("base", "cylinder", [0.9, 0.2, 0.9], "secondary", [0, 0.1, 0]);
      k.add("spire", "cone", [0.34, H, 0.34], "primary", [0, H / 2 + 0.1, 0]);
      k.add("shard", "cone", [0.24, H * 0.68, 0.24], "primary", [0.34, H * 0.36, 0], { radial: 5, turn: [["z", -22]] });
      return { materials: mats(["glassy", "cyan"], stone()), parts: k.parts };
    },
    "fern bush"() {
      const k = kit();
      k.add("core", "sphere", [0.45, 0.3, 0.45], "primary", [0, 0.15, 0]);
      k.add("frond", "box", [0.28, 0.05, 0.85], "secondary", [0, 0.28, 0.42], { radial: 6, turn: [["x", -25]] });
      return { materials: mats(["matte", "forest"], ["matte", "green"]), parts: k.parts };
    },
    campfire() {
      const k = kit();
      k.add("stone", "sphere", [0.22, 0.16, 0.22], "primary", [0.55, 0.08, 0], { radial: 8 });
      k.add("log", "cylinder", [0.12, 0.85, 0.12], "secondary", [0, 0.14, 0], { radial: 3, turn: [["z", 78]] });
      k.add("flame", "cone", [0.36, 0.65, 0.36], "accent", [0, 0.42, 0]);
      return { materials: mats(stone(), wood(), glow()), parts: k.parts };
    },
    "palm tree"() {
      const k = kit();
      const th = u(1.6, 2.2);
      k.add("trunk", "cylinder", [0.22, th, 0.22], "primary", [0, th / 2, 0], { taper: 0.65 });
      k.add("frond", "box", [0.28, 0.05, 0.95], "secondary", [0, th + 0.05, 0.45], { radial: 6, turn: [["x", 22]] });
      return { materials: mats(wood(), ["matte", "green"]), parts: k.parts };
    },
    stump() {
      const k = kit();
      const H = u(0.55, 0.85), D = u(0.75, 1.05);
      k.add("trunk", "cylinder", [D, H, D], "primary", [0, H / 2, 0], { taper: 0.82 });
      k.add("root", "box", [0.2, 0.22, 0.45], "primary", [0, 0.11, D * 0.45], { radial: 4 });
      k.add("ring", "cylinder", [D * 0.72, 0.03, D * 0.72], "secondary", [0, H + 0.015, 0]);
      return { materials: mats(wood(), ["matte", "sand"]), parts: k.parts };
    },

    // ---------- machine (8 train + 2 test) ----------
    generator() {
      const k = kit();
      const W = u(1.3, 1.8), D = u(1.0, 1.3), H = u(0.85, 1.15);
      k.add("frame", "box", [W, 0.14, D], "secondary", [0, 0.07, 0]);
      k.add("engine", "box", [W * 0.78, H, D * 0.78], "primary", [0, 0.14 + H / 2, 0]);
      k.add("flywheel", "cylinder", [H * 0.7, 0.14, H * 0.7], "secondary", [W * 0.45, 0.14 + H * 0.45, 0], { turn: [["z", 90]] });
      k.add("exhaust", "cylinder", [0.1, 0.45, 0.1], "secondary", [-W * 0.25, 0.14 + H + 0.22, 0]);
      k.add("gauge", "cylinder", [0.14, 0.06, 0.14], "accent", [0, 0.14 + H * 0.65, D * 0.42], { turn: [["x", 90]] });
      return { materials: mats(painted(), metal(), glow()), parts: k.parts };
    },
    "tower crane"() {
      const k = kit();
      const H = u(2.2, 2.8), L = u(1.8, 2.4);
      k.add("base", "box", [0.85, 0.16, 0.85], "secondary", [0, 0.08, 0]);
      k.add("mast", "box", [0.3, H, 0.3], "primary", [0, 0.16 + H / 2, 0]);
      k.add("jib", "box", [0.24, 0.22, L], "primary", [0, 0.16 + H + 0.11, L * 0.28]);
      k.add("counterweight", "box", [0.42, 0.34, 0.42], "secondary", [0, 0.16 + H + 0.08, -L * 0.22]);
      k.add("cable", "cylinder", [0.03, 0.9, 0.03], "secondary", [0, 0.16 + H - 0.45, L * 0.62]);
      return { materials: mats(["satin", "yellow"], ["matte", "charcoal"]), parts: k.parts };
    },
    "drill press"() {
      const k = kit();
      const H = u(1.6, 2.1);
      k.add("base", "box", [0.8, 0.14, 1.0], "primary", [0, 0.07, 0]);
      k.add("column", "cylinder", [0.14, H, 0.14], "secondary", [0, 0.14 + H / 2, -0.32]);
      k.add("table", "box", [0.65, 0.08, 0.65], "secondary", [0, H * 0.5, 0.05]);
      k.add("head", "box", [0.45, 0.38, 0.85], "primary", [0, H + 0.05, -0.05]);
      k.add("chuck", "cone", [0.12, 0.35, 0.12], "secondary", [0, H - 0.25, 0.22], { turn: [["x", 180]] });
      return { materials: mats(painted(), metal()), parts: k.parts };
    },
    windmill() {
      const k = kit();
      const H = u(1.8, 2.4), W = u(0.85, 1.15);
      k.add("tower", "cylinder", [W, H, W], "primary", [0, H / 2, 0], { taper: 0.65 });
      k.add("cap", "cone", [W * 0.8, 0.55, W * 0.8], "secondary", [0, H + 0.275, 0]);
      k.add("hub", "cylinder", [0.18, 0.24, 0.18], "trim", [0, H * 0.85, W * 0.42], { turn: [["x", 90]] });
      k.add("sail", "box", [0.18, 1.1, 0.04], "accent", [0, H * 0.85 + 0.55, W * 0.52]);
      k.add("cross sail", "box", [1.1, 0.18, 0.04], "accent", [0, H * 0.85, W * 0.52]);
      return { materials: mats(stone(), wood(), ["matte", "ivory"], metal()), parts: k.parts };
    },
    "conveyor belt"() {
      const k = kit();
      const L = u(2.2, 3.0), W = u(0.8, 1.0), H = u(0.7, 0.9);
      k.add("leg", "box", [0.1, H, 0.1], "secondary", [W * 0.42, H / 2, L * 0.42], { mirror: ["x", "z"] });
      k.add("frame", "box", [W, 0.16, L], "primary", [0, H + 0.08, 0]);
      k.add("belt", "box", [W * 0.88, 0.05, L * 0.96], "trim", [0, H + 0.18, 0]);
      k.add("roller", "cylinder", [0.14, W * 0.92, 0.14], "secondary", [0, H + 0.08, L / 2], { turn: [["z", 90]], mirror: ["z"] });
      return { materials: mats(painted(), metal(), ["matte", "charcoal"]), parts: k.parts };
    },
    "water pump"() {
      const k = kit();
      k.add("base", "box", [0.9, 0.14, 0.9], "secondary", [0, 0.07, 0]);
      k.add("cylinder", "cylinder", [0.4, 0.95, 0.4], "primary", [0, 0.615, 0]);
      k.add("spout", "cylinder", [0.12, 0.45, 0.12], "secondary", [0, 0.72, 0.35], { turn: [["x", 65]] });
      k.add("lever", "box", [0.08, 0.08, 0.85], "accent", [0, 1.05, -0.25], { turn: [["x", -15]] });
      return { materials: mats(painted(), metal(), metal()), parts: k.parts };
    },
    "vending machine"() {
      const k = kit();
      const W = u(1.1, 1.4), D = u(0.85, 1.05), H = u(2.0, 2.4);
      k.add("cabinet", "box", [W, H, D], "primary", [0, H / 2, 0]);
      k.add("window", "box", [W * 0.68, H * 0.56, 0.04], "secondary", [-W * 0.08, H * 0.62, D / 2 + 0.02]);
      k.add("dispenser", "box", [W * 0.68, 0.24, 0.06], "trim", [-W * 0.08, H * 0.16, D / 2 + 0.03]);
      k.add("keypad", "box", [0.16, 0.38, 0.04], "accent", [W * 0.36, H * 0.54, D / 2 + 0.02]);
      return { materials: mats(painted(), glass(), glow(), ["matte", "charcoal"]), parts: k.parts };
    },
    printer() {
      const k = kit();
      const W = u(1.2, 1.5), D = u(0.95, 1.2), H = u(0.55, 0.75);
      k.add("body", "box", [W, H, D], "primary", [0, H / 2, 0], { bevel: 0.02 });
      k.add("scanner lid", "box", [W * 0.96, 0.08, D * 0.96], "secondary", [0, H + 0.04, 0]);
      k.add("paper tray", "box", [W * 0.6, 0.04, 0.45], "accent", [0, 0.14, D / 2 + 0.2]);
      k.add("panel", "box", [0.35, 0.08, 0.14], "trim", [W * 0.26, H - 0.06, D / 2 + 0.05]);
      return { materials: mats(plastic(), plastic(), ["matte", "white"], glow()), parts: k.parts };
    },
    lathe() {
      const k = kit();
      const L = u(2.0, 2.6);
      k.add("bed", "box", [L, 0.26, 0.55], "primary", [0, 0.55, 0]);
      k.add("leg", "box", [0.25, 0.42, 0.5], "secondary", [L * 0.4, 0.21, 0], { mirror: ["x"] });
      k.add("headstock", "box", [0.45, 0.48, 0.48], "primary", [-L * 0.36, 0.92, 0]);
      k.add("tailstock", "box", [0.32, 0.36, 0.36], "secondary", [L * 0.36, 0.86, 0]);
      return { materials: mats(painted(), metal()), parts: k.parts };
    },
    "steam boiler"() {
      const k = kit();
      const D = u(1.0, 1.3), H = u(1.5, 2.0);
      k.add("tank", "cylinder", [D, H, D], "primary", [0, H / 2, 0]);
      k.add("pipe", "cylinder", [0.12, 0.65, 0.12], "secondary", [0, H + 0.32, 0]);
      k.add("gauge", "cylinder", [0.18, 0.06, 0.18], "accent", [0, H * 0.72, D / 2 + 0.03], { turn: [["x", 90]] });
      return { materials: mats(metal(), metal(), glow()), parts: k.parts };
    },

    // ---------- item (8 train + 2 test) ----------
    "potion bottle"() {
      const k = kit();
      const D = u(0.65, 0.9), H = u(0.75, 1.0);
      k.add("flask", "sphere", [D, H, D], "primary", [0, H / 2, 0]);
      k.add("neck", "cylinder", [D * 0.32, 0.3, D * 0.32], "primary", [0, H + 0.12, 0]);
      k.add("cork", "cylinder", [D * 0.26, 0.18, D * 0.26], "secondary", [0, H + 0.34, 0]);
      k.add("liquid", "sphere", [D * 0.78, H * 0.65, D * 0.78], "accent", [0, H * 0.4, 0]);
      return { materials: mats(glass(), wood(), glow()), parts: k.parts };
    },
    "skeleton key"() {
      const k = kit();
      const L = u(1.3, 1.7);
      k.add("bow", "torus", [0.46, 0.09, 0.46], "primary", [0, 0.23, 0]);
      k.add("shaft", "cylinder", [0.08, L, 0.08], "primary", [0, 0.44 + L / 2, 0]);
      k.add("bit", "box", [0.26, 0.28, 0.06], "primary", [0.15, 0.44 + L * 0.82, 0]);
      k.add("collar", "cylinder", [0.14, 0.08, 0.14], "secondary", [0, 0.48, 0]);
      return { materials: mats(metal(), metal()), parts: k.parts };
    },
    "cut gem"() {
      const k = kit();
      const W = u(0.8, 1.1);
      k.add("pavilion", "cone", [W, 0.65, W], "primary", [0, 0.325, 0], { turn: [["x", 180]] });
      k.add("crown", "cone", [W, 0.35, W], "primary", [0, 0.825, 0]);
      k.add("core", "sphere", [W * 0.4, 0.35, W * 0.4], "secondary", [0, 0.6, 0]);
      return { materials: mats(glass(), glow()), parts: k.parts };
    },
    backpack() {
      const k = kit();
      const W = u(0.85, 1.1), H = u(1.0, 1.3), D = u(0.45, 0.6);
      k.add("pack", "box", [W, H, D], "primary", [0, H / 2, 0], { bevel: 0.04 });
      k.add("pocket", "box", [W * 0.72, H * 0.45, 0.18], "secondary", [0, H * 0.3, D / 2 + 0.09], { bevel: 0.02 });
      k.add("flap", "box", [W * 0.96, 0.24, D + 0.06], "secondary", [0, H * 0.92, 0.02]);
      k.add("strap", "box", [0.1, H * 0.78, 0.06], "trim", [W * 0.28, H * 0.48, -D / 2 - 0.03], { mirror: ["x"] });
      return { materials: mats(fabric(), fabric(), ["matte", "brown"]), parts: k.parts };
    },
    scroll() {
      const k = kit();
      const W = u(1.1, 1.4), D = u(0.32, 0.44);
      k.add("parchment", "cylinder", [D, W, D], "primary", [0, D / 2, 0], { turn: [["z", 90]] });
      k.add("rod", "cylinder", [0.09, W + 0.26, 0.09], "secondary", [0, D / 2, 0], { turn: [["z", 90]] });
      k.add("ribbon", "cylinder", [D * 1.06, 0.14, D * 1.06], "accent", [0, D / 2, 0], { turn: [["z", 90]] });
      return { materials: mats(["matte", "cream"], wood(), ["satin", "crimson"]), parts: k.parts };
    },
    "gold coin"() {
      const k = kit();
      const D = u(0.9, 1.2);
      k.add("disc", "cylinder", [D, 0.12, D], "primary", [0, D / 2, 0], { turn: [["x", 90]] });
      k.add("rim", "torus", [D * 0.98, 0.06, D * 0.98], "secondary", [0, D / 2, 0]);
      k.add("emblem", "box", [D * 0.28, D * 0.45, 0.16], "secondary", [0, D / 2, 0]);
      return { materials: mats(["metallic", "gold"], ["polished", "gold"]), parts: k.parts };
    },
    medkit() {
      const k = kit();
      const W = u(1.0, 1.3), H = u(0.7, 0.9), D = u(0.38, 0.5);
      k.add("case", "box", [W, H, D], "primary", [0, H / 2, 0], { bevel: 0.03 });
      k.add("handle", "box", [0.36, 0.1, 0.1], "secondary", [0, H + 0.05, 0]);
      k.add("cross vertical", "box", [0.14, 0.42, 0.04], "accent", [0, H / 2, D / 2 + 0.02]);
      k.add("cross horizontal", "box", [0.42, 0.14, 0.04], "accent", [0, H / 2, D / 2 + 0.02]);
      return { materials: mats(["satin", "white"], ["matte", "charcoal"], ["satin", "red"]), parts: k.parts };
    },
    flashlight() {
      const k = kit();
      const L = u(1.2, 1.6);
      k.add("handle", "cylinder", [0.26, L * 0.72, 0.26], "primary", [0, 0.22, 0], { turn: [["x", 90]] });
      k.add("head", "cylinder", [0.44, L * 0.28, 0.44], "secondary", [0, 0.22, L * 0.5], { turn: [["x", 90]], taper: 1.35 });
      k.add("lens", "cylinder", [0.38, 0.04, 0.38], "accent", [0, 0.22, L * 0.65], { turn: [["x", 90]] });
      return { materials: mats(metal(), plastic(), glow()), parts: k.parts };
    },
    "pocket watch"() {
      const k = kit();
      const D = u(0.85, 1.1);
      k.add("case", "cylinder", [D, 0.18, D], "primary", [0, D / 2, 0], { turn: [["x", 90]] });
      k.add("dial", "cylinder", [D * 0.8, 0.04, D * 0.8], "secondary", [0, D / 2, 0.1], { turn: [["x", 90]] });
      k.add("ring", "torus", [0.22, 0.05, 0.22], "primary", [0, D + 0.1, 0]);
      return { materials: mats(["metallic", "gold"], ["matte", "cream"]), parts: k.parts };
    },
    spellbook() {
      const k = kit();
      const W = u(0.85, 1.1), L = u(1.1, 1.4);
      k.add("cover", "box", [W, 0.24, L], "primary", [0, 0.12, 0], { bevel: 0.02 });
      k.add("pages", "box", [W * 0.9, 0.16, L * 0.9], "secondary", [0.04, 0.12, 0]);
      k.add("emblem", "sphere", [0.2, 0.06, 0.2], "accent", [0, 0.25, 0]);
      return { materials: mats(["matte", "purple"], ["matte", "ivory"], glow()), parts: k.parts };
    },
  };
}
