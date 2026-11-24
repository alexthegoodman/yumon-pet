# Yumon pseudo-code (v2)

A lowercase, untyped, natural-language form of TypeScript that fits `yumon_bpe` (the
tokenizer lowercases; `{ } [ ] : , " \n` are single special tokens, indentation spaces are
not). Used to fine-tune the Pet decoder (`yumon_cp1`) on code with plain continued
pretraining. Keywords are whole English words and common std calls are a closed set of
phrases, so a harness can convert every form back. Converting back to TypeScript is not
built yet.

## Rules (scripts/pseudo/to_pseudo.mjs)

| TypeScript | Pseudo-code |
|---|---|
| `getUserById`, `UserCache`, `MAX_SIZE` | `get_user_by_id`, `user_cache`, `max_size` (whole text lowercased) |
| types, generics, `as`, `!`, `?.`, interfaces, type aliases, modifiers | dropped |
| `function f(a, b = 1, ...xs)` / `const f = (a) => x` | `function f taking a, b defaulting to 1, rest xs {` / `function f taking a {` `finish with x` `}` |
| `async`, generator | `async function`, `generator function` |
| arrow / function expressions | `function taking x giving expr`, `function taking x {` ... `}` |
| `const x = v`, `let x;`, `const { a, b } = o` | `variable x is v`, `variable x`, `take a, b from o` |
| `x = v`, `x += n`, `x -= n`, `x++`, `x >>= 1` | `set x to v`, `increase x by n`, `decrease x by n`, `increase x by 1`, `set x to x >> 1` |
| `return x`, `return`, `throw new Error(m)` | `finish with x`, `finish`, `fail with m` |
| `break`, `continue` | `stop loop`, `skip to next` |
| `===` `!==` `<` `>` `<=` `>=` | `is` `is not` `is below` `is above` `is at most` `is at least` |
| `&&` `\|\|` `!x` `??` `**` | `and` `or` `not x` `or else` `to the power of` |
| `x == null`, `typeof x === "string"`, `x instanceof Y`, `k in o` | `x is nothing`, `x is a string`, `x is a y`, `o has k` |
| `null`, `undefined`, `this.x`, `this` | `nothing`, `nothing`, `my x`, `self` |
| `[]`, `{}`, `...xs`, `await p` | `empty array`, `empty object`, `all of xs`, `wait for p` |
| `c ? a : b` | `(if c then a otherwise b)` |
| `if` / `else if` / `else` | `if c {` `} otherwise if c {` `} otherwise {` `}` |
| `for (let i = 0; i < n; i++)` | `for each i from 0 below n {` (`through`, `down through`, `stepping by k`; other shapes `loop starting with ... while ... then ... {`) |
| `for (const x of xs)`, `for (const k in o)`, `xs.forEach((x, i) => ...)` | `for each x in xs {`, `for each k in keys of o {`, `for each x at i in xs {` |
| `while`, `do ... while` | `while c {`, `repeat {` ... `} while c` |
| `switch` / `case` / `default` | `check x {` `when 1:` `otherwise:` |
| `try` / `catch (e)` / `finally` | `try {` `} on error e {` `} finally {` |
| class / extends / fields / constructor / get / set | `class a extends b {`, `field x is v`, `constructor taking ...`, `property x {`, `setter x taking v {` |
| `constructor(private x: T)` | `set my x to x` after `super(...)` |
| `/** doc */` and `//` comments before declarations, members and statements | `note: ...` (one line; JSDoc tag lines dropped) |
| strings over 48 chars | cut at a word, `...` appended |

Idioms (only these; any other call stays `f(a, b)` / `x.m(a)`):

| Call | Phrase |
|---|---|
| `xs.length`, `xs.push(a)` (statement) | `length of xs`, `add a to xs` |
| `xs.includes(y)`, `s.has(k)`, `xs.indexOf(y)` | `xs contains y`, `s has k`, `position of y in xs` |
| `xs.map(x => e)`, `.filter`, `.find`, `.findIndex`, `.some`, `.every` | `(e for each x in xs)`, `(each x in xs where c)`, `(first x in xs where c)`, `(position of first x in xs where c)`, `(any x ...)`, `(every x ...)` |
| `.join(s)`, `.split(s)`, `.trim()`, `.toLowerCase()`, `.toUpperCase()`, `.toString()` | `xs joined with s`, `s split by d`, `trimmed s`, `lowercase of s`, `uppercase of s`, `text of x` |
| `.slice(a)`, `.slice(a, b)`, `.replace(a, b)`, `.startsWith`, `.endsWith` | `xs from a on`, `xs from a up to b`, `s with a replaced by b`, `s starts with p`, `s ends with p` |
| `.reverse()`, `.sort(f)`, `.pop()`, `.shift()`, `.concat(b)` | `reversed xs`, `xs sorted by f`, `last removed from xs`, `first removed from xs`, `xs followed by b` |
| `new Array(n).fill(v)`, `Array.from(x)`, `Array.isArray(x)` | `array of n copies of v`, `array of x`, `x is an array` |
| `Math.max/min/floor/ceil/round/abs/sqrt/pow/random` | `max of a, b`, `floor of x`, `absolute value of x`, `square root of x`, `a to the power of b`, `random number` |
| `JSON.parse/stringify`, `Object.keys/values/entries/assign` | `parse json s`, `json text of o`, `keys of o`, `copy b into a` |
| `String(x)`, `Number(x)`, `parseInt(x)`, `Number.isInteger(x)` | `text of x`, `number of x`, `whole number of x`, `x is a whole number` |
| `console.log/warn/error`, `Date.now()`, `new Date()` | `print x`, `warn x`, `print error x`, `current time`, `current date` |
| `setTimeout(f, ms)`, `setInterval`, `clearTimeout(t)` | `after ms ms run f`, `every ms ms run f`, `cancel timer t` |
| `await Promise.all(ps)`, `/re/.test(s)` | `wait for all ps`, `s matches pattern /re/` |
| `fs.readdir/readFile/writeFile/exists/mkdir/rm(Sync)`, `path.join/dirname/basename/extname` | `files in directory d`, `contents of file p`, `write data to file p`, `file p exists`, `make directory d`, `delete file p`, `path of a, b`, `folder of p`, `file name of p`, `extension of p` |

No semicolons, no indentation, one statement per line. Phrases used as a receiver of `.x`,
`[i]` or a call get parens. Unsupported (unit skipped): tagged templates, `x++` inside an
expression, JSX (`.tsx` is not read).

## Units and the mix (scripts/pseudo/prep.mjs)

Units: top-level functions, top-level `const f = () => {}`, class methods wrapped in their
class header, and whole classes that fit (which replace their methods; field-only classes
are dropped). Kept: 40-254 `yumon_bpe` tokens (hyperfield's tokenizer port, same counts as
Rust), at least two real body lines, no base64-like or non-Latin runs, deduplicated, at
most 6 per file.

Groups and target shares: algorithms 15% (TheAlgorithms/TypeScript, doocs/leetcode
`Solution.ts`, trekhleb/javascript-algorithms `.js`), utilities 25% (es-toolkit, date-fns,
remeda, radash), app-self 40% (app units with at most 25% references outside the unit and
known globals), app-glue 20% (other app units). A group short of its share passes the rest to
app-self, then utilities, app-glue, algorithms. Round-robin over repos inside each group.

Skipped paths: node_modules, dist, build, generated, fixtures, test(s), docs, locale,
benchmarks, `.d.ts`, `.test/.spec/.bench/.test-d/.stories`. `.js` is read only from
trekhleb/javascript-algorithms.

## Building the cache

```
cd scripts/pseudo && npm install && cd ../..
node scripts/pseudo/prep.mjs --src D:/projects/ts-code --out training-cache/pseudo-ts --max 16384
cargo run --release --bin cache_samples -- --files training-cache/pseudo-ts/units.jsonl \
  --kind pseudo-code --output training-cache/pseudo-ts/samples.bin --max-seq-len 256 --force
cargo run --release --bin train_code -- --config configs/yumon-pseudo-ts-cp1.json --check
```

`--kind pseudo-code` (`FileKind::PseudoCode`) makes one whole plain-text sample per record
(PromptReply / plain-text-v1, the format cp1 was trained on) with `repo/file` as the sample
source, so validation holds out whole files. Outputs: `units.jsonl`, `preview.md` (TS next
to pseudo-code, a few per group), `stats.json`.

2026-11-22 v2 run on D:/projects/ts-code (13 repos; added clones: TheAlgorithms/TypeScript
19b4ced, doocs/leetcode 4f23de2 sparse `Solution.ts`, trekhleb/javascript-algorithms
85293e3, toss/es-toolkit 24e7a7b, date-fns a9739fb, remeda c341f28, radash 4cab190):
20,994 files, 74,403 units; candidates algorithms 2,623, utilities 920, app-self 16,998,
app-glue 3,797. Kept 16,384: algorithms 2,458, utilities 920, app-self 9,729, app-glue
3,277; 2.26M tokens, mean 138, p90 222. 39 s.

## Training

`configs/yumon-pseudo-ts-cp1.json`: cp1's shape, `init_checkpoint`
`checkpoints/runpod/yumon_cp1`, out_dir `checkpoints/yumon-pseudo-ts-v2-cp1`, batch 4, LR
1e-4 -> 1e-5, 3 epochs (4,013 batches each), validation 2% of files (332 samples),
`eval_stage: "pseudo"` (`pseudo_eval_prompts` in train.rs: a `note:` line plus a function
head in v2 syntax). The v1 run (`checkpoints/yumon-pseudo-ts-cp1`, code-like v1 syntax)
reached val top-3 71% before it was stopped; v1 output looked plausible but was not usable.

## Preview

`pseudo_preview` (src/bin/pseudo_preview.rs, WGPU) continues starting comments as written
(no chat separator), stops when the prompt's braces close, on EOS, a 3-line loop, 12
identical tokens in a row (`runaway`) or `--max-tokens`, and writes `<checkpoint>/preview.md`
with a summary: braces closed, brackets balanced, lines in v2 forms.

```
cargo run --release --bin pseudo_preview -- --checkpoint <run dir>
cargo run --release --bin pseudo_preview -- --checkpoint <run dir> \
  --prompt "note: sum the numbers.\nfunction sum taking numbers {" --modes greedy,t0.6 --samples 4
```

`--prompts FILE` takes prompts separated by blank lines; `--repeat-penalty` (default 1.15)
applies to word tokens of the last 64 generated, never to punctuation. Training eval prompts
for `eval_stage` pseudo/code now skip the chat separator too (`decoder_model::RAW_CONTINUATION`).

v2 at batch 2000 of epoch 1 (val 2.11, top-3 73%), 15 built-in prompts x (greedy + 2 at t0.6),
~28 ms/token on UHD 770: penalty 1.0: 44% closed, 58% balanced, 98% of lines in known forms;
penalty 1.15: 51% closed, 36% balanced, 95% known, 11 of 45 runaways (`if (((((`). Output
uses the v2 forms but not the prompt's meaning (`sum` loops over `nums` and finishes with false).
