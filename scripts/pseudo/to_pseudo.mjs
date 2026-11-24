// TypeScript -> Yumon pseudo-code v2 (docs/PSEUDO_CODE.md): natural-language keywords
// (`function`, `variable`, `finish with`, `is`, `otherwise`), a closed set of idiom
// phrases for common std calls, no types, braces, one statement per line, lowercase.
// Anything the converter does not know throws Unsupported, and that unit is skipped.
import ts from "typescript";

export class Unsupported extends Error {}

const K = ts.SyntaxKind;

/** getUserByID -> get_user_by_id, MAX_SIZE -> max_size, _private stays _private. */
export function snake(name) {
  const lead = name.match(/^[_$#]*/)[0];
  const rest = name.slice(lead.length)
    .replace(/([a-z0-9])([A-Z])/g, "$1_$2")
    .replace(/([A-Z]+)([A-Z][a-z])/g, "$1_$2");
  return (lead + rest).toLowerCase();
}

const MAX_STRING = 48;
function str(s) {
  if (s.length > MAX_STRING) s = s.slice(0, MAX_STRING).replace(/\s+\S*$/, "") + "...";
  return JSON.stringify(s);
}

/** Globals the idiom table and the self-containment score treat as known. */
export const KNOWN_GLOBALS = new Set(["Math", "JSON", "Object", "Array", "console", "fs", "path", "Date", "Promise",
  "Number", "String", "Boolean", "Map", "Set", "WeakMap", "WeakSet", "Error", "TypeError", "RangeError", "RegExp",
  "setTimeout", "clearTimeout", "setInterval", "clearInterval", "parseInt", "parseFloat", "isNaN", "isFinite",
  "Symbol", "BigInt", "Infinity", "NaN", "undefined", "encodeURIComponent", "decodeURIComponent", "structuredClone",
  "fetch", "process", "Buffer", "URL", "AbortController", "queueMicrotask", "globalThis", "Reflect"]);

const CMP = {
  [K.EqualsEqualsEqualsToken]: "is", [K.EqualsEqualsToken]: "is",
  [K.ExclamationEqualsEqualsToken]: "is not", [K.ExclamationEqualsToken]: "is not",
  [K.LessThanToken]: "is below", [K.GreaterThanToken]: "is above",
  [K.LessThanEqualsToken]: "is at most", [K.GreaterThanEqualsToken]: "is at least",
  [K.AmpersandAmpersandToken]: "and", [K.BarBarToken]: "or", [K.QuestionQuestionToken]: "or else",
  [K.AsteriskAsteriskToken]: "to the power of",
};
const COMPOUND = {
  [K.PlusEqualsToken]: ["increase", "by"], [K.MinusEqualsToken]: ["decrease", "by"],
  [K.AsteriskEqualsToken]: ["multiply", "by"], [K.SlashEqualsToken]: ["divide", "by"],
};
const TYPEOF_NAMES = { string: "a string", number: "a number", boolean: "a boolean", function: "a function",
  object: "an object", undefined: "nothing", bigint: "a bigint", symbol: "a symbol" };

const isNullish = (e) => e.kind === K.NullKeyword || (ts.isIdentifier(e) && e.text === "undefined");
const simple = (s) => /^[\w.$#\[\]"]+$/.test(s) || /^my [\w.$#]+$/.test(s) || /^"(?:[^"\\]|\\.)*"$/.test(s);
/** True when s is one parenthesized group: `(a) + (b)` is not. */
function wrapped(s) {
  if (!s.startsWith("(") || !s.endsWith(")")) return false;
  let depth = 0;
  for (let i = 0; i < s.length; i++) {
    if (s[i] === "(") depth++;
    else if (s[i] === ")" && --depth === 0 && i < s.length - 1) return false;
  }
  return true;
}
const paren = (s) => (simple(s) || wrapped(s) || /^-?[\d.]+n?$/.test(s) ? s : `(${s})`);

class Emitter {
  constructor(sf) { this.sf = sf; }

  name(n) {
    if (!n) return "";
    if (ts.isIdentifier(n) || ts.isPrivateIdentifier(n)) return snake(n.text);
    if (ts.isStringLiteral(n)) return str(n.text);
    if (ts.isNumericLiteral(n)) return n.text;
    if (ts.isComputedPropertyName(n)) return `[${this.expr(n.expression)}]`;
    return this.binding(n);
  }

  binding(n) {
    if (ts.isIdentifier(n)) return snake(n.text);
    if (ts.isObjectBindingPattern(n)) {
      const parts = n.elements.map((e) => {
        let s = e.dotDotDotToken ? "rest " : "";
        if (e.propertyName) s += `${this.name(e.propertyName)} as ${this.binding(e.name)}`;
        else s += this.binding(e.name);
        if (e.initializer) s += ` defaulting to ${this.expr(e.initializer)}`;
        return s;
      });
      return parts.length ? `{ ${parts.join(", ")} }` : "{}";
    }
    if (ts.isArrayBindingPattern(n)) {
      const parts = n.elements.map((e) => {
        if (ts.isOmittedExpression(e)) return "_";
        let s = (e.dotDotDotToken ? "rest " : "") + this.binding(e.name);
        if (e.initializer) s += ` defaulting to ${this.expr(e.initializer)}`;
        return s;
      });
      return `[${parts.join(", ")}]`;
    }
    throw new Unsupported(`binding ${K[n.kind]}`);
  }

  /** ` taking a, b defaulting to 1, rest args` or "" when there are none. */
  params(ps) {
    const list = ps
      .filter((p) => !(ts.isIdentifier(p.name) && p.name.text === "this"))
      .map((p) => {
        let s = (p.dotDotDotToken ? "rest " : "") + this.binding(p.name);
        if (p.initializer) s += ` defaulting to ${this.expr(p.initializer)}`;
        return s;
      });
    return list.length ? ` taking ${list.join(", ")}` : "";
  }

  /** Lines of a block or single statement, without the braces; lead comments become notes. */
  body(n, extra = []) {
    if (!n) return [...extra];
    if (!ts.isBlock(n)) return [...extra, ...this.stmt(n)];
    return [...extra, ...n.statements.flatMap((s) => [...noteLines(this.sf, s, 120), ...this.stmt(s)])];
  }

  block(head, n, extra) {
    return [`${head} {`, ...this.body(n, extra), "}"];
  }

  mods(n) {
    const m = ts.getCombinedModifierFlags(n);
    return (m & ts.ModifierFlags.Static ? "static " : "") + (m & ts.ModifierFlags.Async ? "async " : "");
  }

  fnBody(n) {
    if (!n.body) throw new Unsupported("no body");
    if (ts.isBlock(n.body)) return this.body(n.body);
    return [`finish with ${this.expr(n.body)}`];
  }

  func(n, name, mods = this.mods(n)) {
    const kw = n.asteriskToken ? "generator function" : "function";
    return [`${mods}${kw}${name ? ` ${name}` : ""}${this.params(n.parameters)} {`, ...this.fnBody(n), "}"];
  }

  /** Constructor parameter properties become `set my x to x`. */
  paramProps(n) {
    return n.parameters
      .filter((p) => ts.isIdentifier(p.name) && ts.getCombinedModifierFlags(p) &
        (ts.ModifierFlags.Public | ts.ModifierFlags.Private | ts.ModifierFlags.Protected | ts.ModifierFlags.Readonly))
      .map((p) => `set my ${snake(p.name.text)} to ${snake(p.name.text)}`);
  }

  member(m) {
    const flags = ts.getCombinedModifierFlags(m);
    if (flags & ts.ModifierFlags.Abstract || flags & ts.ModifierFlags.Ambient) return [];
    const st = flags & ts.ModifierFlags.Static ? "static " : "";
    if (ts.isConstructorDeclaration(m)) {
      if (!m.body) return [];
      // Parameter properties are assigned after `super(...)`, as TS does.
      const lines = this.body(m.body);
      const first = m.body.statements[0];
      const at = first && ts.isExpressionStatement(first) && ts.isCallExpression(first.expression) &&
        first.expression.expression.kind === K.SuperKeyword ? 1 : 0;
      lines.splice(at, 0, ...this.paramProps(m));
      return [`constructor${this.params(m.parameters)} {`, ...lines, "}"];
    }
    if (ts.isMethodDeclaration(m)) {
      if (!m.body) return [];
      return this.func(m, this.name(m.name));
    }
    if (ts.isGetAccessorDeclaration(m)) {
      if (!m.body) return [];
      return [`${st}property ${this.name(m.name)} {`, ...this.body(m.body), "}"];
    }
    if (ts.isSetAccessorDeclaration(m)) {
      if (!m.body) return [];
      return [`${st}setter ${this.name(m.name)}${this.params(m.parameters)} {`, ...this.body(m.body), "}"];
    }
    if (ts.isPropertyDeclaration(m)) {
      const f = m.initializer;
      if (f && (ts.isArrowFunction(f) || ts.isFunctionExpression(f))) {
        return [`${st}${this.mods(f)}function ${this.name(m.name)}${this.params(f.parameters)} {`, ...this.fnBody(f), "}"];
      }
      return [`${st}field ${this.name(m.name)}${f ? ` is ${this.expr(f)}` : ""}`];
    }
    if (ts.isIndexSignatureDeclaration(m) || ts.isSemicolonClassElement(m)) return [];
    if (ts.isClassStaticBlockDeclaration(m)) return this.block("static", m.body);
    throw new Unsupported(`member ${K[m.kind]}`);
  }

  classHead(n) {
    let head = `class ${n.name ? snake(n.name.text) : ""}`.trimEnd();
    for (const h of n.heritageClauses ?? []) {
      if (h.token === K.ExtendsKeyword) head += ` extends ${this.expr(h.types[0].expression)}`;
    }
    return head;
  }

  cls(n) {
    return [`${this.classHead(n)} {`, ...n.members.flatMap((m) => [...noteLines(this.sf, m, 120), ...this.member(m)]), "}"];
  }

  varDecl(d) {
    if (!d.initializer) return `variable ${this.binding(d.name)}`;
    // `const { a, b } = o` reads `take a, b from o`.
    if (ts.isObjectBindingPattern(d.name) && d.name.elements.every((e) => !e.propertyName && !e.initializer && !e.dotDotDotToken && ts.isIdentifier(e.name))) {
      return `take ${d.name.elements.map((e) => snake(e.name.text)).join(", ")} from ${this.expr(d.initializer)}`;
    }
    return `variable ${this.binding(d.name)} is ${this.expr(d.initializer)}`;
  }

  varDecls(list) {
    return list.declarations.map((d) => this.varDecl(d));
  }

  /** `for (let i = a; i < b; i++)` -> `for each i from a below b`; null when it is not that shape. */
  countedFor(s) {
    const init = s.initializer, cond = s.condition, inc = s.incrementor;
    if (!init || !cond || !inc || !ts.isVariableDeclarationList(init) || init.declarations.length !== 1) return null;
    const d = init.declarations[0];
    if (!ts.isIdentifier(d.name) || !d.initializer) return null;
    const v = d.name.text;
    if (!ts.isBinaryExpression(cond) || !ts.isIdentifier(cond.left) || cond.left.text !== v) return null;
    let step = null;
    if ((ts.isPostfixUnaryExpression(inc) || ts.isPrefixUnaryExpression(inc)) && ts.isIdentifier(inc.operand) && inc.operand.text === v) {
      step = inc.operator === K.PlusPlusToken ? 1 : inc.operator === K.MinusMinusToken ? -1 : null;
    } else if (ts.isBinaryExpression(inc) && ts.isIdentifier(inc.left) && inc.left.text === v &&
      (inc.operatorToken.kind === K.PlusEqualsToken || inc.operatorToken.kind === K.MinusEqualsToken)) {
      step = (inc.operatorToken.kind === K.PlusEqualsToken ? "" : "-") + this.expr(inc.right);
    }
    if (step === null) return null;
    const down = step === -1 || String(step).startsWith("-");
    const op = cond.operatorToken.kind;
    const bound = { [K.LessThanToken]: "below", [K.LessThanEqualsToken]: "through",
      [K.GreaterThanToken]: "down to above", [K.GreaterThanEqualsToken]: "down through" }[op];
    if (!bound || down !== (op === K.GreaterThanToken || op === K.GreaterThanEqualsToken)) return null;
    const stepText = step === 1 || step === -1 ? "" : ` stepping by ${String(step).replace(/^-/, "")}`;
    return `for each ${snake(v)} from ${this.expr(d.initializer)} ${bound} ${this.expr(cond.right)}${stepText}`;
  }

  stmt(s) {
    switch (s.kind) {
      case K.VariableStatement: return this.varDecls(s.declarationList);
      case K.ExpressionStatement: return this.exprStmt(s.expression);
      case K.ReturnStatement: return [s.expression ? `finish with ${this.expr(s.expression)}` : "finish"];
      case K.ThrowStatement: {
        const e = s.expression;
        // `throw new Error(m)` -> `fail with m`; other error types keep their name.
        if (ts.isNewExpression(e) && ts.isIdentifier(e.expression) && e.expression.text === "Error" && (e.arguments?.length ?? 0) <= 1) {
          return [e.arguments?.length ? `fail with ${this.expr(e.arguments[0])}` : "fail"];
        }
        return [`fail with ${this.expr(e)}`];
      }
      case K.BreakStatement: return [s.label ? `stop loop ${snake(s.label.text)}` : "stop loop"];
      case K.ContinueStatement: return [s.label ? `skip to next ${snake(s.label.text)}` : "skip to next"];
      case K.EmptyStatement: return [];
      case K.Block: return ["{", ...this.body(s), "}"];
      case K.IfStatement: {
        const out = [`if ${this.cond(s.expression)} {`, ...this.body(s.thenStatement)];
        let e = s.elseStatement;
        while (e && ts.isIfStatement(e)) {
          out.push(`} otherwise if ${this.cond(e.expression)} {`, ...this.body(e.thenStatement));
          e = e.elseStatement;
        }
        if (e) out.push("} otherwise {", ...this.body(e));
        out.push("}");
        return out;
      }
      case K.ForStatement: {
        const counted = this.countedFor(s);
        if (counted) return this.block(counted, s.statement);
        const init = !s.initializer ? "" : ts.isVariableDeclarationList(s.initializer)
          ? this.varDecls(s.initializer).join(" and ") : this.exprStmt(s.initializer).join(" and ");
        const cond = s.condition ? ` while ${this.cond(s.condition)}` : "";
        const inc = s.incrementor ? ` then ${this.exprStmt(s.incrementor).join(" and ")}` : "";
        return this.block(`loop${init ? ` starting with ${init}` : ""}${cond}${inc}`, s.statement);
      }
      case K.ForOfStatement: case K.ForInStatement: {
        const v = ts.isVariableDeclarationList(s.initializer)
          ? this.binding(s.initializer.declarations[0].name) : this.expr(s.initializer);
        const src = ts.isForInStatement(s) ? `keys of ${paren(this.expr(s.expression))}` : this.expr(s.expression);
        return this.block(`for each ${v} in ${s.awaitModifier ? "awaited " : ""}${src}`, s.statement);
      }
      case K.WhileStatement: return this.block(`while ${this.cond(s.expression)}`, s.statement);
      case K.DoStatement: return ["repeat {", ...this.body(s.statement), `} while ${this.cond(s.expression)}`];
      case K.SwitchStatement: {
        const out = [`check ${this.expr(s.expression)} {`];
        for (const c of s.caseBlock.clauses) {
          out.push(ts.isCaseClause(c) ? `when ${this.expr(c.expression)}:` : "otherwise:");
          out.push(...c.statements.flatMap((x) => this.stmt(x)));
        }
        out.push("}");
        return out;
      }
      case K.TryStatement: {
        const out = ["try {", ...this.body(s.tryBlock)];
        if (s.catchClause) {
          const v = s.catchClause.variableDeclaration;
          out.push(v ? `} on error ${this.binding(v.name)} {` : "} on error {", ...this.body(s.catchClause.block));
        }
        if (s.finallyBlock) out.push("} finally {", ...this.body(s.finallyBlock));
        out.push("}");
        return out;
      }
      case K.LabeledStatement: {
        const [first, ...rest] = this.stmt(s.statement);
        return [`${snake(s.label.text)}: ${first}`, ...rest];
      }
      case K.FunctionDeclaration: return this.func(s, s.name ? snake(s.name.text) : "");
      case K.ClassDeclaration: return this.cls(s);
      case K.InterfaceDeclaration: case K.TypeAliasDeclaration: return [];
      case K.EnumDeclaration: {
        const ms = s.members.map((m) => this.name(m.name) + (m.initializer ? ` is ${this.expr(m.initializer)}` : ""));
        return [`options ${snake(s.name.text)}: ${ms.join(", ")}`];
      }
      default: throw new Unsupported(`statement ${K[s.kind]}`);
    }
  }

  /** Conditions drop their outer parens. */
  cond(e) {
    while (ts.isParenthesizedExpression(e)) e = e.expression;
    return this.expr(e);
  }

  /** Statement forms of an expression: assignments, `x++`, `xs.push(a)`, `xs.forEach(...)`. */
  exprStmt(e) {
    while (ts.isParenthesizedExpression(e)) e = e.expression;
    if ((ts.isPostfixUnaryExpression(e) || ts.isPrefixUnaryExpression(e)) &&
        (e.operator === K.PlusPlusToken || e.operator === K.MinusMinusToken)) {
      return [`${e.operator === K.PlusPlusToken ? "increase" : "decrease"} ${this.expr(e.operand)} by 1`];
    }
    if (ts.isBinaryExpression(e)) {
      const op = e.operatorToken.kind;
      if (op === K.EqualsToken) return [`set ${this.expr(e.left)} to ${this.expr(e.right)}`];
      if (COMPOUND[op]) return [`${COMPOUND[op][0]} ${this.expr(e.left)} ${COMPOUND[op][1]} ${this.expr(e.right)}`];
      const plain = { [K.PercentEqualsToken]: "%", [K.LessThanLessThanEqualsToken]: "<<", [K.GreaterThanGreaterThanEqualsToken]: ">>",
        [K.GreaterThanGreaterThanGreaterThanEqualsToken]: ">>>", [K.AmpersandEqualsToken]: "&", [K.BarEqualsToken]: "|",
        [K.CaretEqualsToken]: "^", [K.AsteriskAsteriskEqualsToken]: "to the power of", [K.AmpersandAmpersandEqualsToken]: "and" }[op];
      if (plain) {
        const left = this.expr(e.left);
        return [`set ${left} to ${left} ${plain} ${paren(this.expr(e.right))}`];
      }
      if (op === K.QuestionQuestionEqualsToken || op === K.BarBarEqualsToken) {
        return [`if ${this.expr(e.left)} is missing set it to ${this.expr(e.right)}`];
      }
    }
    if (ts.isCallExpression(e) && ts.isPropertyAccessExpression(e.expression)) {
      const m = e.expression.name.text, recv = e.expression.expression, args = e.arguments;
      if (m === "push" && args.length >= 1) return [`add ${args.map((a) => paren(this.expr(a))).join(", ")} to ${this.expr(recv)}`];
      if (m === "forEach" && args.length === 1 && (ts.isArrowFunction(args[0]) || ts.isFunctionExpression(args[0]))) {
        const f = args[0];
        const ps = f.parameters.map((p) => this.binding(p.name));
        if (ps.length >= 1 && ps.length <= 2) {
          const head = `for each ${ps[0]}${ps[1] ? ` at ${ps[1]}` : ""} in ${this.expr(recv)}`;
          return ts.isBlock(f.body) ? this.block(head, f.body) : [`${head} {`, ...this.exprStmt(f.body), "}"];
        }
      }
    }
    return this.expr(e).split("\n");
  }

  /** A receiver of `.x`, `[i]` or `(...)`: phrases (idioms, `my x`, `new x`) get parens. */
  recv(e) {
    const s = this.expr(e);
    return /^[\w.$#\[\]"()]+$/.test(s) || /^my [\w.$#]+$/.test(s) ? s : `(${s})`;
  }

  args(list) {
    return (list ?? []).map((a) => this.expr(a)).join(", ");
  }

  /** `(x) => expr` with one plain parameter and an expression body: [name, body expression]. */
  lambda(f) {
    if (!f || !(ts.isArrowFunction(f) || ts.isFunctionExpression(f))) return null;
    if (f.parameters.length !== 1 || !ts.isIdentifier(f.parameters[0].name)) return null;
    let body = f.body;
    if (ts.isBlock(body)) {
      if (body.statements.length !== 1 || !ts.isReturnStatement(body.statements[0]) || !body.statements[0].expression) return null;
      body = body.statements[0].expression;
    }
    return [snake(f.parameters[0].name.text), body];
  }

  /** The closed idiom table; null when the call is not one of them. */
  idiom(e) {
    const callee = e.expression;
    const args = e.arguments;
    const a = (i) => this.expr(args[i]);
    if (ts.isIdentifier(callee)) {
      const fn = callee.text;
      if (fn === "setTimeout" && args.length === 2) return `after ${paren(a(1))} ms run ${a(0)}`;
      if (fn === "setInterval" && args.length === 2) return `every ${paren(a(1))} ms run ${a(0)}`;
      if ((fn === "clearTimeout" || fn === "clearInterval") && args.length === 1) return `cancel timer ${a(0)}`;
      if (fn === "String" && args.length === 1) return `text of ${paren(a(0))}`;
      if (fn === "Number" && args.length === 1) return `number of ${paren(a(0))}`;
      if (fn === "Boolean" && args.length === 1) return `truth of ${paren(a(0))}`;
      if (fn === "parseInt" && args.length >= 1) return `whole number of ${paren(a(0))}`;
      if (fn === "parseFloat" && args.length === 1) return `number of ${paren(a(0))}`;
      return null;
    }
    if (!ts.isPropertyAccessExpression(callee)) return null;
    const m = callee.name.text;
    const recv = callee.expression;
    const r = () => paren(this.expr(recv));
    if (ts.isIdentifier(recv) && KNOWN_GLOBALS.has(recv.text)) {
      const g = recv.text;
      const one = args.length === 1;
      if (g === "Math") {
        if (["max", "min"].includes(m) && args.length >= 1) return `${m} of ${this.args(args)}`;
        if (["floor", "ceil", "round", "abs", "sqrt", "sign", "trunc", "log", "exp", "log2", "log10"].includes(m) && one) {
          return `${{ sqrt: "square root", abs: "absolute value", trunc: "whole part", log: "natural log" }[m] ?? m} of ${paren(a(0))}`;
        }
        if (m === "pow" && args.length === 2) return `${paren(a(0))} to the power of ${paren(a(1))}`;
        if (m === "random" && !args.length) return "random number";
      }
      if (g === "JSON" && m === "parse" && one) return `parse json ${paren(a(0))}`;
      if (g === "JSON" && m === "stringify" && args.length >= 1) return `json text of ${paren(a(0))}`;
      if (g === "Object" && ["keys", "values", "entries"].includes(m) && one) return `${m} of ${paren(a(0))}`;
      if (g === "Object" && m === "assign" && args.length >= 2) return `copy ${args.slice(1).map((x) => this.expr(x)).join(", ")} into ${a(0)}`;
      if (g === "Array" && m === "isArray" && one) return `${paren(a(0))} is an array`;
      if (g === "Array" && m === "from" && one) return `array of ${paren(a(0))}`;
      if (g === "Number" && m === "isInteger" && one) return `${paren(a(0))} is a whole number`;
      if (g === "Number" && m === "isNaN" && one) return `${paren(a(0))} is not a number`;
      if (g === "Date" && m === "now" && !args.length) return "current time";
      if (g === "console" && ["log", "info", "debug"].includes(m)) return `print ${this.args(args)}`;
      if (g === "console" && m === "warn") return `warn ${this.args(args)}`;
      if (g === "console" && m === "error") return `print error ${this.args(args)}`;
      if (g === "Promise" && m === "all" && one) return `all of promises ${paren(a(0))}`;
      if (g === "Promise" && m === "resolve" && args.length <= 1) return args.length ? `resolved ${paren(a(0))}` : "resolved nothing";
      if (g === "fs") {
        const base = m.replace(/Sync$/, "");
        if (base === "readdir" && args.length >= 1) return `files in directory ${paren(a(0))}`;
        if (base === "readFile" && args.length >= 1) return `contents of file ${paren(a(0))}`;
        if ((base === "writeFile" || base === "appendFile") && args.length >= 2) {
          return `${base === "writeFile" ? "write" : "append"} ${paren(a(1))} to file ${paren(a(0))}`;
        }
        if (base === "exists" && one) return `file ${paren(a(0))} exists`;
        if (base === "mkdir" && args.length >= 1) return `make directory ${paren(a(0))}`;
        if ((base === "rm" || base === "unlink") && args.length >= 1) return `delete file ${paren(a(0))}`;
      }
      if (g === "path" && m === "join") return `path of ${this.args(args)}`;
      if (g === "path" && ["dirname", "basename", "extname"].includes(m) && args.length >= 1) {
        return `${{ dirname: "folder", basename: "file name", extname: "extension" }[m]} of ${paren(a(0))}`;
      }
    }
    // `new Array(n).fill(v)` / `Array(n).fill(v)` -> `array of n copies of v`.
    if (m === "fill" && args.length === 1 && (ts.isNewExpression(recv) || ts.isCallExpression(recv)) &&
      ts.isIdentifier(recv.expression) && recv.expression.text === "Array" && recv.arguments?.length === 1) {
      return `array of ${paren(this.expr(recv.arguments[0]))} copies of ${paren(a(0))}`;
    }
    if (m === "test" && args.length === 1 && recv.kind === K.RegularExpressionLiteral) {
      return `${paren(a(0))} matches pattern ${recv.text}`;
    }
    const lam = this.lambda(args[0]);
    switch (m) {
      case "includes": if (args.length === 1) return `${r()} contains ${paren(a(0))}`; break;
      case "has": if (args.length === 1) return `${r()} has ${paren(a(0))}`; break;
      case "indexOf": if (args.length === 1) return `position of ${paren(a(0))} in ${r()}`; break;
      case "startsWith": if (args.length === 1) return `${r()} starts with ${paren(a(0))}`; break;
      case "endsWith": if (args.length === 1) return `${r()} ends with ${paren(a(0))}`; break;
      case "join": if (args.length <= 1) return `${r()} joined with ${args.length ? a(0) : '","'}`; break;
      case "split": if (args.length === 1) return `${r()} split by ${paren(a(0))}`; break;
      case "trim": if (!args.length) return `trimmed ${r()}`; break;
      case "toLowerCase": if (!args.length) return `lowercase of ${r()}`; break;
      case "toUpperCase": if (!args.length) return `uppercase of ${r()}`; break;
      case "toString": if (!args.length) return `text of ${r()}`; break;
      case "slice": case "substring":
        if (args.length === 1) return `${r()} from ${paren(a(0))} on`;
        if (args.length === 2) return `${r()} from ${paren(a(0))} up to ${paren(a(1))}`;
        break;
      case "replace": case "replaceAll":
        if (args.length === 2) return `${r()} with ${paren(a(0))} replaced by ${paren(a(1))}`; break;
      case "reverse": if (!args.length) return `reversed ${r()}`; break;
      case "sort": return args.length ? `${r()} sorted by ${paren(a(0))}` : `sorted ${r()}`;
      case "pop": if (!args.length) return `last removed from ${r()}`; break;
      case "shift": if (!args.length) return `first removed from ${r()}`; break;
      case "concat": if (args.length >= 1) return `${r()} followed by ${this.args(args)}`; break;
      case "map": if (lam && args.length === 1) return `(${this.expr(lam[1])} for each ${lam[0]} in ${this.expr(recv)})`; break;
      case "filter": if (lam && args.length === 1) return `(each ${lam[0]} in ${this.expr(recv)} where ${this.expr(lam[1])})`; break;
      case "find": if (lam && args.length === 1) return `(first ${lam[0]} in ${this.expr(recv)} where ${this.expr(lam[1])})`; break;
      case "findIndex": if (lam && args.length === 1) return `(position of first ${lam[0]} in ${this.expr(recv)} where ${this.expr(lam[1])})`; break;
      case "some": if (lam && args.length === 1) return `(any ${lam[0]} in ${this.expr(recv)} where ${this.expr(lam[1])})`; break;
      case "every": if (lam && args.length === 1) return `(every ${lam[0]} in ${this.expr(recv)} where ${this.expr(lam[1])})`; break;
    }
    return null;
  }

  expr(e) {
    switch (e.kind) {
      case K.Identifier: return e.text === "undefined" ? "nothing" : snake(e.text);
      case K.PrivateIdentifier: return snake(e.text);
      case K.ThisKeyword: return "self";
      case K.SuperKeyword: return "super";
      case K.ImportKeyword: return "import";
      case K.NullKeyword: return "nothing";
      case K.TrueKeyword: return "true";
      case K.FalseKeyword: return "false";
      case K.NumericLiteral: case K.BigIntLiteral: return e.text;
      case K.StringLiteral: case K.NoSubstitutionTemplateLiteral: return str(e.text);
      case K.RegularExpressionLiteral: return `pattern ${e.text}`;
      case K.TemplateExpression: {
        const parts = [];
        if (e.head.text) parts.push(str(e.head.text));
        for (const span of e.templateSpans) {
          parts.push(paren(this.expr(span.expression)));
          if (span.literal.text) parts.push(str(span.literal.text));
        }
        // `${a}${b}` must stay text: start with "" unless a literal leads.
        if (!e.head.text && !(parts[1] ?? "").startsWith('"')) parts.unshift('""');
        return parts.join(" + ");
      }
      case K.ParenthesizedExpression: {
        let inner = e.expression;
        while (ts.isAsExpression(inner) || ts.isSatisfiesExpression(inner) || ts.isNonNullExpression(inner) ||
          ts.isTypeAssertionExpression(inner) || ts.isParenthesizedExpression(inner)) inner = inner.expression;
        return paren(this.expr(inner));
      }
      case K.AsExpression: case K.SatisfiesExpression: case K.NonNullExpression:
      case K.TypeAssertionExpression: case K.ExpressionWithTypeArguments:
        return this.expr(e.expression);
      case K.PropertyAccessExpression: {
        const name = e.name.text;
        if (name === "length") return `length of ${paren(this.expr(e.expression))}`;
        if (e.expression.kind === K.ThisKeyword) return `my ${this.name(e.name)}`;
        return `${this.recv(e.expression)}.${this.name(e.name)}`;
      }
      case K.ElementAccessExpression: return `${this.recv(e.expression)}[${this.expr(e.argumentExpression)}]`;
      case K.CallExpression: {
        const id = this.idiom(e);
        if (id !== null) return id;
        return `${this.recv(e.expression)}(${this.args(e.arguments)})`;
      }
      case K.NewExpression: {
        const name = this.expr(e.expression);
        if (ts.isIdentifier(e.expression) && e.expression.text === "Date" && !e.arguments?.length) return "current date";
        return e.arguments?.length ? `new ${name}(${this.args(e.arguments)})` : `new ${name}`;
      }
      case K.AwaitExpression: {
        const inner = e.expression;
        if (ts.isCallExpression(inner) && ts.isPropertyAccessExpression(inner.expression) &&
          ts.isIdentifier(inner.expression.expression) && inner.expression.expression.text === "Promise" &&
          inner.expression.name.text === "all" && inner.arguments.length === 1) {
          return `wait for all ${paren(this.expr(inner.arguments[0]))}`;
        }
        return `wait for ${this.expr(inner)}`;
      }
      case K.YieldExpression: return `produce${e.asteriskToken ? " all of" : ""}${e.expression ? ` ${this.expr(e.expression)}` : ""}`;
      case K.TypeOfExpression: return `type of ${paren(this.expr(e.expression))}`;
      case K.VoidExpression: return `ignore ${this.expr(e.expression)}`;
      case K.DeleteExpression: return `remove ${this.expr(e.expression)}`;
      case K.SpreadElement: case K.SpreadAssignment: return `all of ${paren(this.expr(e.expression))}`;
      case K.PrefixUnaryExpression: {
        if (e.operator === K.ExclamationToken) return `not ${paren(this.expr(e.operand))}`;
        if (e.operator === K.PlusPlusToken || e.operator === K.MinusMinusToken) {
          throw new Unsupported("prefix increment in expression");
        }
        return `${ts.tokenToString(e.operator)}${this.expr(e.operand)}`;
      }
      case K.PostfixUnaryExpression: throw new Unsupported("postfix increment in expression");
      case K.BinaryExpression: return this.binary(e);
      case K.ConditionalExpression:
        return `(if ${this.cond(e.condition)} then ${this.expr(e.whenTrue)} otherwise ${this.expr(e.whenFalse)})`;
      case K.ArrayLiteralExpression:
        if (!e.elements.length) return "empty array";
        return `[${e.elements.map((x) => ts.isOmittedExpression(x) ? "_" : this.expr(x)).join(", ")}]`;
      case K.ObjectLiteralExpression: {
        if (!e.properties.length) return "empty object";
        const props = e.properties.map((p) => {
          if (ts.isPropertyAssignment(p)) return `${this.name(p.name)}: ${this.expr(p.initializer)}`;
          if (ts.isShorthandPropertyAssignment(p)) return this.name(p.name);
          if (ts.isSpreadAssignment(p)) return this.expr(p);
          if (ts.isMethodDeclaration(p)) return this.func(p, this.name(p.name)).join("\n");
          if (ts.isGetAccessorDeclaration(p)) return [`property ${this.name(p.name)} {`, ...this.body(p.body), "}"].join("\n");
          if (ts.isSetAccessorDeclaration(p)) return [`setter ${this.name(p.name)}${this.params(p.parameters)} {`, ...this.body(p.body), "}"].join("\n");
          throw new Unsupported(`object member ${K[p.kind]}`);
        });
        // Members with bodies go one per line; plain data stays on one line.
        if (props.some((p) => p.includes("\n"))) return `{\n${props.join(",\n")}\n}`;
        return `{ ${props.join(", ")} }`;
      }
      case K.ArrowFunction: case K.FunctionExpression: {
        const asy = this.mods(e);
        const kw = e.asteriskToken ? "generator function" : "function";
        const name = ts.isFunctionExpression(e) && e.name ? ` ${snake(e.name.text)}` : "";
        if (!ts.isBlock(e.body)) return `${asy}${kw}${this.params(e.parameters)} giving ${this.expr(e.body)}`;
        return [`${asy}${kw}${name}${this.params(e.parameters)} {`, ...this.body(e.body), "}"].join("\n");
      }
      case K.ClassExpression: return this.cls(e).join("\n");
      case K.OmittedExpression: return "_";
      case K.MetaProperty: return `${ts.tokenToString(e.keywordToken)}.${e.name.text}`;
      default: throw new Unsupported(`expression ${K[e.kind]}`);
    }
  }

  binary(e) {
    const op = e.operatorToken.kind;
    const L = e.left, R = e.right;
    if (op === K.CommaToken) return `${this.expr(L)}, ${this.expr(R)}`;
    if (op === K.EqualsToken || COMPOUND[op]) return `(${this.exprStmt(e).join(" ")})`;
    const eq = op === K.EqualsEqualsEqualsToken || op === K.EqualsEqualsToken;
    const ne = op === K.ExclamationEqualsEqualsToken || op === K.ExclamationEqualsToken;
    if (eq || ne) {
      const not = ne ? " not" : "";
      // `typeof x === "string"` -> `x is a string`.
      for (const [t, lit] of [[L, R], [R, L]]) {
        if (ts.isTypeOfExpression(t) && ts.isStringLiteral(lit) && TYPEOF_NAMES[lit.text]) {
          return `${paren(this.expr(t.expression))} is${not} ${TYPEOF_NAMES[lit.text]}`;
        }
      }
      if (isNullish(R)) return `${paren(this.expr(L))} is${not} nothing`;
      if (isNullish(L)) return `${paren(this.expr(R))} is${not} nothing`;
    }
    if (op === K.InstanceOfKeyword) return `${paren(this.expr(L))} is a ${this.expr(R)}`;
    if (op === K.InKeyword) return `${paren(this.expr(R))} has ${paren(this.expr(L))}`;
    const word = CMP[op] ?? ts.tokenToString(op);
    const side = (x) => {
      const s = this.expr(x);
      // Nested logic keeps its parens so `a and (b or c)` stays unambiguous.
      return ts.isBinaryExpression(x) && x.operatorToken.kind !== op && CMP[x.operatorToken.kind] ? `(${s})` : s;
    };
    return `${side(L)} ${word} ${side(R)}`;
  }
}

/** Lint and tool directives are not notes. */
const DIRECTIVE = /eslint|prettier|ts-ignore|ts-expect|@ts-|biome|istanbul|#region|#endregion|c8 ignore|webpack|vite-ignore/i;

/** Leading `/** ... *\/` or `//` comments of a node as one `note:` line (tags dropped). */
function noteLines(sf, node, max = 240) {
  const text = sf.text;
  const ranges = ts.getLeadingCommentRanges(text, node.getFullStart()) ?? [];
  const out = [];
  for (const r of ranges) {
    let c = text.slice(r.pos, r.end);
    if (c.startsWith("/*")) {
      c = c.replace(/^\/\*+/, "").replace(/\*+\/$/, "").split(/\r?\n/).map((l) => l.replace(/^\s*\*\s?/, ""));
      // Stop at the first tag line: @param/@example blocks are long and code-like.
      const stop = c.findIndex((l) => /^\s*@/.test(l));
      c = (stop >= 0 ? c.slice(0, stop) : c).join(" ");
    } else {
      c = c.slice(2);
    }
    if (DIRECTIVE.test(c)) continue;
    c = c.replace(/\{@link\s+([^}|\s]+)[^}]*\}/g, "$1").replace(/[`*]/g, "").replace(/\s+/g, " ").trim();
    if (c && !/^[-=_/\s]*$/.test(c)) out.push(c);
  }
  if (!out.length) return [];
  let joined = out.join(" ");
  if (joined.length > max) joined = joined.slice(0, max).replace(/\s+\S*$/, "") + " ...";
  return [`note: ${joined}`];
}

/**
 * Share of a unit's value references that point outside it: not a parameter, local,
 * own function/class name, or known global. Property names after `.` do not count.
 */
function externalShare(node) {
  const declared = new Set();
  const refs = [];
  const visit = (n) => {
    if ((ts.isParameter(n) || ts.isVariableDeclaration(n) || ts.isBindingElement(n)) && n.name) {
      const add = (b) => {
        if (ts.isIdentifier(b)) declared.add(b.text);
        else if (ts.isObjectBindingPattern(b) || ts.isArrayBindingPattern(b)) b.elements.forEach((el) => !ts.isOmittedExpression(el) && add(el.name));
      };
      add(n.name);
    }
    if ((ts.isFunctionDeclaration(n) || ts.isClassDeclaration(n) || ts.isFunctionExpression(n)) && n.name) declared.add(n.name.text);
    if (ts.isIdentifier(n)) {
      const p = n.parent;
      const isPropName = (ts.isPropertyAccessExpression(p) && p.name === n) || (ts.isPropertyAssignment(p) && p.name === n) ||
        ((ts.isMethodDeclaration(p) || ts.isPropertyDeclaration(p) || ts.isGetAccessorDeclaration(p) || ts.isSetAccessorDeclaration(p)) && p.name === n) ||
        (ts.isBindingElement(p) && p.propertyName === n) || ts.isTypeReferenceNode(p) || ts.isQualifiedName(p) ||
        ts.isExpressionWithTypeArguments(p) || ts.isHeritageClause(p);
      if (!isPropName) refs.push(n.text);
    }
    if (!ts.isTypeNode(n)) ts.forEachChild(n, visit);
  };
  visit(node);
  if (!refs.length) return 0;
  const ext = refs.filter((r) => !declared.has(r) && !KNOWN_GLOBALS.has(r)).length;
  return ext / refs.length;
}

/**
 * Units of one source file: top-level functions, top-level `const f = () => {}`,
 * class methods wrapped in their class header, and whole classes.
 * Returns { units: [{ kind, name, line, text, source, external }], skipped }.
 */
export function fileUnits(path, source) {
  const kind = /\.[cm]?js$/.test(path) ? ts.ScriptKind.JS : ts.ScriptKind.TS;
  const sf = ts.createSourceFile(path, source, ts.ScriptTarget.Latest, true, kind);
  const em = new Emitter(sf);
  const units = [];
  const skipped = {};
  const add = (kind, name, node, build, outerNote = true) => {
    try {
      const lines = [...(outerNote ? noteLines(sf, node) : []), ...build()];
      units.push({ kind, name, line: sf.getLineAndCharacterOfPosition(node.getStart()).line + 1,
        text: lines.join("\n").toLowerCase(), source: node.getText(sf), external: externalShare(node) });
    } catch (err) {
      if (!(err instanceof Unsupported)) throw err;
      skipped[err.message] = (skipped[err.message] ?? 0) + 1;
    }
  };
  // `export default function` and namespaces are not units; their contents are skipped.
  for (const s of sf.statements) {
    if (ts.isFunctionDeclaration(s) && s.body) {
      add("function", s.name?.text ?? "default", s, () => em.func(s, s.name ? snake(s.name.text) : ""));
    } else if (ts.isVariableStatement(s) && s.declarationList.declarations.length === 1) {
      const d = s.declarationList.declarations[0];
      const f = d.initializer;
      if (f && ts.isIdentifier(d.name) && (ts.isArrowFunction(f) || ts.isFunctionExpression(f))) {
        add("function", d.name.text, s, () => [`${em.mods(f)}function ${snake(d.name.text)}${em.params(f.parameters)} {`, ...em.fnBody(f), "}"]);
      }
    } else if (ts.isClassDeclaration(s) && s.name) {
      add("class", s.name.text, s, () => em.cls(s));
      for (const m of s.members) {
        if ((ts.isMethodDeclaration(m) || ts.isConstructorDeclaration(m) || ts.isGetAccessorDeclaration(m)) && m.body) {
          const name = ts.isConstructorDeclaration(m) ? "constructor" : m.name.getText(sf);
          add("method", `${s.name.text}.${name}`, m, () => [`${em.classHead(s)} {`, ...noteLines(sf, m), ...em.member(m), "}"], false);
        }
      }
    }
  }
  return { units, skipped };
}
