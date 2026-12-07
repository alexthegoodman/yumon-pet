// Sort a TypeScript units.jsonl easiest-first using TypeScript AST structural complexity
// (cyclomatic, cognitive, control-flow depth, state mutations, Halstead volume).
//
//   node scripts/pseudo/sort_ts.mjs --in training-cache/raw-ts/units.jsonl
import fs from "node:fs";
import ts from "typescript";

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => {
  if (a.startsWith("--")) acc.push([a.slice(2), all[i + 1]]);
  return acc;
}, []));

const IN = args.in ?? "training-cache/raw-ts/units.jsonl";
const OUT = args.out ?? IN;
const WEIGHTS = [0.25, 0.30, 0.20, 0.15, 0.10];

const ASSIGN_OPS = new Set([
  ts.SyntaxKind.EqualsToken, ts.SyntaxKind.PlusEqualsToken, ts.SyntaxKind.MinusEqualsToken,
  ts.SyntaxKind.AsteriskEqualsToken, ts.SyntaxKind.SlashEqualsToken, ts.SyntaxKind.PercentEqualsToken,
  ts.SyntaxKind.AsteriskAsteriskEqualsToken, ts.SyntaxKind.LessThanLessThanEqualsToken,
  ts.SyntaxKind.GreaterThanGreaterThanEqualsToken, ts.SyntaxKind.GreaterThanGreaterThanGreaterThanEqualsToken,
  ts.SyntaxKind.AmpersandEqualsToken, ts.SyntaxKind.BarEqualsToken, ts.SyntaxKind.CaretEqualsToken,
  ts.SyntaxKind.BarBarEqualsToken, ts.SyntaxKind.AmpersandAmpersandEqualsToken, ts.SyntaxKind.QuestionQuestionEqualsToken,
]);

const LOGICAL_OPS = new Set([
  ts.SyntaxKind.AmpersandAmpersandToken, ts.SyntaxKind.BarBarToken, ts.SyntaxKind.QuestionQuestionToken,
]);

function analyzeTs(code) {
  const sf = ts.createSourceFile("unit.ts", code, ts.ScriptTarget.Latest, true, ts.ScriptKind.TS);
  let cc = 1;
  let cognitive = 0;
  let depth = 0;
  let maxDepth = 0;
  let mutations = 0;

  function visit(node) {
    const isControl =
      ts.isIfStatement(node) || ts.isForStatement(node) || ts.isForInStatement(node) ||
      ts.isForOfStatement(node) || ts.isWhileStatement(node) || ts.isDoStatement(node) ||
      ts.isSwitchStatement(node) || ts.isCatchClause(node) || ts.isConditionalExpression(node);

    if (isControl) {
      cognitive += 1 + depth;
      depth += 1;
      if (depth > maxDepth) maxDepth = depth;
    }

    if (ts.isIfStatement(node)) {
      cc += 1;
      if (node.elseStatement && !ts.isIfStatement(node.elseStatement)) cognitive += 1;
    } else if (
      ts.isForStatement(node) || ts.isForInStatement(node) || ts.isForOfStatement(node) ||
      ts.isWhileStatement(node) || ts.isDoStatement(node) || ts.isCaseClause(node) ||
      ts.isCatchClause(node) || ts.isConditionalExpression(node)
    ) {
      cc += 1;
    } else if (ts.isBinaryExpression(node)) {
      if (LOGICAL_OPS.has(node.operatorToken.kind)) {
        cc += 1;
        cognitive += 1;
      }
      if (ASSIGN_OPS.has(node.operatorToken.kind)) mutations += 1;
    } else if (ts.isPrefixUnaryExpression(node) || ts.isPostfixUnaryExpression(node)) {
      if (node.operator === ts.SyntaxKind.PlusPlusToken || node.operator === ts.SyntaxKind.MinusMinusToken) {
        mutations += 1;
      }
    } else if (ts.isVariableDeclarationList(node) && (node.flags & ts.NodeFlags.Const) === 0) {
      mutations += node.declarations.length;
    } else if (ts.isDeleteExpression(node)) {
      mutations += 1;
    }

    ts.forEachChild(node, visit);
    if (isControl) depth -= 1;
  }
  visit(sf);

  // Halstead volume via TypeScript scanner tokens
  const scanner = ts.createScanner(ts.ScriptTarget.Latest, true, ts.LanguageVariant.Standard, code);
  const ops = new Set();
  const operands = new Set();
  let totalOps = 0;
  let totalOperands = 0;
  for (let tok = scanner.scan(); tok !== ts.SyntaxKind.EndOfFileToken; tok = scanner.scan()) {
    const text = scanner.getTokenText();
    if (
      tok === ts.SyntaxKind.Identifier || tok === ts.SyntaxKind.NumericLiteral ||
      tok === ts.SyntaxKind.StringLiteral || tok === ts.SyntaxKind.NoSubstitutionTemplateLiteral ||
      tok === ts.SyntaxKind.BigIntLiteral || tok === ts.SyntaxKind.RegularExpressionLiteral
    ) {
      operands.add(text);
      totalOperands += 1;
    } else {
      ops.add(tok);
      totalOps += 1;
    }
  }
  const vocab = ops.size + operands.size;
  const length = totalOps + totalOperands;
  const halstead = vocab > 1 ? length * Math.log2(vocab) : 0;

  return [cc, cognitive, maxDepth, mutations, halstead];
}

function percentileRanks(values) {
  const n = values.length;
  const indexed = values.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
  const ranks = new Float64Array(n);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && indexed[j + 1][0] === indexed[i][0]) j++;
    const avg = n > 1 ? ((i + j) / 2) / (n - 1) : 0;
    for (let k = i; k <= j; k++) ranks[indexed[k][1]] = avg;
    i = j + 1;
  }
  return ranks;
}

const lines = fs.readFileSync(IN, "utf8").split("\n").filter((l) => l.trim().length > 0);
const units = lines.map((l) => JSON.parse(l));
const metrics = units.map((u) => analyzeTs(u.text));

const ranks = [0, 1, 2, 3, 4].map((col) => percentileRanks(metrics.map((m) => m[col])));
const scored = units.map((u, i) => {
  const score = WEIGHTS.reduce((acc, w, col) => acc + w * ranks[col][i], 0);
  return { u, score, metrics: metrics[i] };
});

scored.sort((a, b) => (a.score - b.score) || ((a.u.tokens ?? 0) - (b.u.tokens ?? 0)));

fs.writeFileSync(OUT, scored.map((s) => JSON.stringify(s.u)).join("\n") + "\n");

const pct = (p) => scored[Math.min(scored.length - 1, Math.floor(scored.length * p))];
console.log(`Sorted ${scored.length} TypeScript units easiest-first -> ${OUT}`);
for (const [label, item] of [["min", scored[0]], ["p25", pct(0.25)], ["p50", pct(0.5)], ["p75", pct(0.75)], ["max", scored.at(-1)]]) {
  const [cc, cog, d, mut, hal] = item.metrics;
  console.log(`  ${label.padEnd(3)}: score=${item.score.toFixed(3)} tokens=${item.u.tokens} cc=${cc} cog=${cog} depth=${d} mut=${mut} hal=${hal.toFixed(0)} (${item.u.repo}/${item.u.name})`);
}
