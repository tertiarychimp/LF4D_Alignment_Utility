import fs from "node:fs/promises";

const [sourcePath, outputPath] = process.argv.slice(2);
if (!sourcePath || !outputPath) throw new Error("Usage: node build_ncc_lookup.mjs <manifest.json> <output.csv>");

const manifest = JSON.parse(await fs.readFile(sourcePath, "utf8"));
const cases = [...new Set(manifest.results.map((row) => row.moving_image))];
const workflows = [...new Set(manifest.results.map((row) => row.workflow))];
const rowsByWorkflow = new Map(workflows.map((workflow) => [workflow, new Map()]));
for (const row of manifest.results) rowsByWorkflow.get(row.workflow).set(row.moving_image, row.ncc_overlap);

const quote = (value) => `"${String(value).replaceAll('"', '""')}"`;
const lines = [["Workflow", ...cases], ...workflows.map((workflow) => [
  workflow,
  ...cases.map((image) => rowsByWorkflow.get(workflow).get(image).toFixed(6)),
])].map((row) => row.map(quote).join(","));
await fs.writeFile(outputPath, `${lines.join("\r\n")}\r\n`, "utf8");
