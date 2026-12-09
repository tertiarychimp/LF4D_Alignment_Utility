import fs from "node:fs/promises";
import path from "node:path";

const [resultsRoot, outputPath] = process.argv.slice(2);
if (!resultsRoot || !outputPath) throw new Error("Usage: node build_ncc_review_page.mjs <results-root> <output-html>");

async function findResultFiles(directory) {
  const entries = await fs.readdir(directory, { withFileTypes: true });
  const nested = await Promise.all(entries.map(async (entry) => {
    const target = path.join(directory, entry.name);
    if (entry.isDirectory()) return findResultFiles(target);
    return entry.name === "result.json" ? [target] : [];
  }));
  return nested.flat();
}

const files = await findResultFiles(resultsRoot);
const entries = (await Promise.all(files.map(async (file) => {
  const result = JSON.parse(await fs.readFile(file, "utf8"));
  if (!(result.ncc_overlap > 0.8 && result.ncc_overlap < 0.95)) return null;
  const imagePath = path.join(path.dirname(file), result.outputs.central_views_jpg);
  return {
    workflow: result.workflow,
    ncc: result.ncc_overlap,
    r2: result.r_squared_overlap,
    image: path.relative(path.dirname(outputPath), imagePath).split(path.sep).join("/"),
    caseName: path.basename(path.dirname(path.dirname(file))),
  };
}))).filter(Boolean).sort((a, b) => a.ncc - b.ncc || a.caseName.localeCompare(b.caseName));

const escape = (value) => String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
const cards = entries.map((entry) => `
  <article>
    <h2>${escape(entry.caseName)}</h2>
    <p>${escape(entry.workflow)} · NCC ${entry.ncc.toFixed(4)} · R² ${entry.r2.toFixed(4)}</p>
    <img src="${encodeURI(entry.image)}" alt="${escape(entry.caseName)} — ${escape(entry.workflow)}" loading="lazy">
  </article>`).join("\n");

await fs.writeFile(outputPath, `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NCC review: 0.80–0.95</title><style>
body { margin: 0 auto; max-width: 1600px; padding: 2rem; background: #101419; color: #edf2f7; font: 16px/1.45 Arial, sans-serif; }
h1 { margin: 0 0 .25rem; } .summary { color: #b9c7d6; margin: 0 0 2rem; }
article { margin: 0 0 2rem; padding: 1rem; background: #18212b; border: 1px solid #2d3e50; border-radius: 8px; }
h2 { margin: 0; font-size: 1.05rem; } p { color: #b9c7d6; margin: .35rem 0 1rem; } img { display: block; width: 100%; height: auto; }
</style></head><body><h1>Alignment review: 0.80 &lt; NCC &lt; 0.95</h1><p class="summary">${entries.length} workflow results. Each image is XY → XZ → YZ, left to right; reference is green and aligned moving image is red.</p>${cards}</body></html>\n`, "utf8");
console.log(`Wrote ${entries.length} review cards to ${outputPath}`);
