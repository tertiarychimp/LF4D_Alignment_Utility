import fs from "node:fs/promises";
import path from "node:path";

const [root, outputPath] = process.argv.slice(2);
if (!root || !outputPath) throw new Error("Usage: node build_gated_review_page.mjs <result-root> <output-html>");
const escape = (value) => String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
const folders = (await fs.readdir(root, { withFileTypes: true })).filter((entry) => entry.isDirectory()).map((entry) => entry.name).sort();
const entries = await Promise.all(folders.map(async (folder) => {
  const resultPath = path.join(root, folder, "result.json");
  const result = JSON.parse(await fs.readFile(resultPath, "utf8"));
  return { folder, result, image: `${encodeURIComponent(folder)}/final_orthogonal_views.jpg` };
}));
const cards = entries.map(({ folder, result, image }) => {
  const stages = result.stages.map((stage) => `${stage.name}: NCC ${stage.metrics.ncc.toFixed(4)}`).join(" → ");
  return `<article><h2>${escape(folder)}</h2><p>${escape(stages)}</p><p>Final: ${escape(result.final_transform)} · NCC ${result.final_metrics.ncc.toFixed(4)} · R² ${result.final_metrics.r_squared.toFixed(4)}</p><img src="${image}" alt="${escape(folder)} final alignment panels"></article>`;
}).join("\n");
await fs.writeFile(outputPath, `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Gated 90pcFill alignment results</title><style>body{max-width:1600px;margin:0 auto;padding:2rem;background:#101419;color:#edf2f7;font:16px/1.45 Arial,sans-serif}h1{margin:0 0 .3rem}article{margin:0 0 2rem;padding:1rem;background:#18212b;border:1px solid #2d3e50;border-radius:8px}h2{margin:0;font-size:1.05rem}p{margin:.4rem 0;color:#c7d5e3}img{width:100%;display:block;margin-top:1rem}</style></head><body><h1>Gated 90pcFill alignment evaluation</h1><p>XY → XZ → YZ panels. Reference is green; final aligned moving image is red. Each case title lists executed stages and their masked NCC.</p>${cards}</body></html>\n`, "utf8");
console.log(`Wrote ${entries.length} review cards.`);
