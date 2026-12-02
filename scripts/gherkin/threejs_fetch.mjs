// Downloads ccore/ThreeJS-3D-GLB-Assets (MIT, https://huggingface.co/datasets/ccore/ThreeJS-3D-GLB-Assets)
// `conversations` subset through the HF datasets-server rows API (JSON, 100 rows per request; no
// parquet reader needed) and keeps what asset_3d_import.mjs uses: id, title, domain, split, the user
// prompt and the assistant's HTML. The reasoning traces are dropped.
//
//   node scripts/gherkin/threejs_fetch.mjs [--out data/threejs-glb-assets]
import fs from "node:fs";
import path from "node:path";
import { parseArgs } from "./lib.mjs";

const args = parseArgs();
const OUT = args.out ?? "data/threejs-glb-assets";
const API = "https://datasets-server.huggingface.co/rows?dataset=ccore/ThreeJS-3D-GLB-Assets&config=conversations";
fs.mkdirSync(OUT, { recursive: true });
const file = path.join(OUT, "conversations.jsonl");
const prior = fs.existsSync(file) ? fs.readFileSync(file, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l)) : [];
const have = new Set(prior.map((r) => r.id));
const out = fs.createWriteStream(file, { flags: "a" });

async function rows(split, offset) {
  for (let attempt = 0; ; attempt++) {
    const r = await fetch(`${API}&split=${split}&offset=${offset}&length=100`);
    if (r.ok) return r.json();
    if (attempt >= 4) throw new Error(`${split}@${offset}: HTTP ${r.status} ${await r.text()}`);
    // 429s clear after a minute or so.
    await new Promise((res) => setTimeout(res, (r.status === 429 ? 30000 : 2000) * (attempt + 1)));
  }
}

for (const split of ["train", "validation"]) {
  // Rows were written in order, so resume after the ones already on disk.
  let offset = prior.filter((r) => r.split === split).length, total = Infinity, added = 0;
  while (offset < total) {
    const page = await rows(split, offset);
    total = page.num_rows_total;
    for (const { row } of page.rows) {
      if (have.has(row.id)) continue;
      const msg = (role) => row.messages.find((m) => m.role === role)?.content ?? "";
      out.write(JSON.stringify({ id: row.id, title: row.title, domain: row.domain, split, user: msg("user"), html: msg("assistant") }) + "\n");
      have.add(row.id);
      added++;
    }
    offset += page.rows.length;
    process.stdout.write(`\r${split}: ${offset}/${total}`);
    if (!page.rows.length) break;
  }
  console.log(`\n${split}: ${added} new rows`);
}
out.end();
