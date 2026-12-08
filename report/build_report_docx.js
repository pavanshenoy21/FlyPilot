// Phase 15: Word version of docs/13_final_report.md (the markdown stays the single source).
// Handles the subset the report uses: # / ## headings, paragraphs, **bold**, *italic*, `code`,
// "- " and "1. " lists, > quotes, | tables |, and lines "Figure: `path`" (the image is embedded).
//
//   npm install --prefix logs/jobs/node docx
//   NODE_PATH=logs/jobs/node/node_modules node report/build_report_docx.js
// Writes FlyPilot_Final_Report.docx in the project root.

const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, ImageRun, Table, TableRow, TableCell,
  WidthType, ShadingType, AlignmentType, LevelFormat, BorderStyle,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const SRC = process.argv[2] || path.join(ROOT, "docs/13_final_report.md");
const OUT = process.argv[3] || path.join(ROOT, "FlyPilot_Final_Report.docx");
const FONT = "Calibri";
const PAGE_W = 11906 - 2 * 1134; // A4 width minus 2 cm margins, in DXA

function runs(text, base = {}) {
  // **bold**, *italic*, `code`
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let last = 0;
  for (const m of text.matchAll(re)) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, ...base }));
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", size: 20, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}

function image(rel) {
  const p = path.join(ROOT, rel);
  if (!fs.existsSync(p)) return new Paragraph({ children: runs(`[missing figure: ${rel}]`, { italics: true }) });
  const buf = fs.readFileSync(p);
  // PNG size from the IHDR chunk
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const maxW = 600; // px at 96 dpi, about 15.9 cm
  const scale = Math.min(1, maxW / w);
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 60 },
    children: [new ImageRun({ type: "png", data: buf, transformation: { width: Math.round(w * scale), height: Math.round(h * scale) } })],
  });
}

function table(rows) {
  const cells = rows.map((r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
  const body = cells.filter((r) => !r.every((c) => /^-+$/.test(c)));
  const n = body[0].length;
  const colW = Math.floor(PAGE_W / n);
  const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
  return new Table({
    width: { size: colW * n, type: WidthType.DXA },
    columnWidths: Array(n).fill(colW),
    rows: body.map((r, i) => new TableRow({
      tableHeader: i === 0,
      children: r.map((c) => new TableCell({
        width: { size: colW, type: WidthType.DXA },
        borders: { top: border, bottom: border, left: border, right: border },
        shading: i === 0 ? { type: ShadingType.CLEAR, fill: "E8EEF7", color: "auto" } : undefined,
        margins: { top: 40, bottom: 40, left: 80, right: 80 },
        children: [new Paragraph({ children: runs(c, { size: 19, bold: i === 0 }) })],
      })),
    })),
  });
}

const lines = fs.readFileSync(SRC, "utf8").split("\n");
const children = [];
let para = [];
let listInstance = 0;
const flush = () => {
  if (para.length) {
    children.push(new Paragraph({ spacing: { after: 120 }, children: runs(para.join(" ")) }));
    para = [];
  }
};
for (let i = 0; i < lines.length; i++) {
  const line = lines[i];
  const fig = line.match(/^(?:\*\*)?Figure:?(?:\*\*)?\s*`([^`]+)`/) || line.match(/Figure: `([^`]+\.png)`/);
  if (/^# /.test(line)) { flush(); children.push(new Paragraph({ heading: HeadingLevel.TITLE, children: runs(line.slice(2)) })); }
  else if (/^## /.test(line)) { flush(); children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs(line.slice(3)) })); }
  else if (/^### /.test(line)) { flush(); children.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: runs(line.slice(4)) })); }
  else if (/^\|/.test(line)) {
    flush();
    const rows = [];
    while (i < lines.length && /^\|/.test(lines[i])) rows.push(lines[i++]);
    i--;
    children.push(table(rows));
    children.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
  } else if (/^\s*- /.test(line)) {
    flush();
    let text = line.replace(/^\s*- /, "");
    while (i + 1 < lines.length && /^\s{2,}\S/.test(lines[i + 1]) && !/^\s*- /.test(lines[i + 1])) text += " " + lines[++i].trim();
    children.push(new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 60 }, children: runs(text) }));
  } else if (/^\d+\. /.test(line)) {
    flush();
    if (/^1\. /.test(line)) listInstance++; // each list restarts at 1
    let text = line.replace(/^\d+\. /, "");
    while (i + 1 < lines.length && /^\s{2,}\S/.test(lines[i + 1])) text += " " + lines[++i].trim();
    children.push(new Paragraph({ numbering: { reference: "numbers", level: 0, instance: listInstance }, spacing: { after: 60 }, children: runs(text) }));
  } else if (/^> /.test(line)) {
    flush();
    let text = line.slice(2);
    while (i + 1 < lines.length && /^> /.test(lines[i + 1])) text += " " + lines[++i].slice(2);
    children.push(new Paragraph({ indent: { left: 400 }, spacing: { after: 120 }, children: runs(text, { italics: true, color: "555555" }) }));
  } else if (line.trim() === "") flush();
  else {
    para.push(line.trim());
    if (fig) { flush(); children.push(image(fig[1])); }
  }
}
flush();

const doc = new Document({
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 36, bold: true, color: "C00000" }, paragraph: { spacing: { before: 0, after: 160 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 28, bold: true, color: "002060" }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 24, bold: true, color: "002060" }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 400, hanging: 260 } } } }] },
      { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 400, hanging: 300 } } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } } },
    children,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });
