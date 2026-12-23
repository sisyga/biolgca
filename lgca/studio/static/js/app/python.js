// Python code with colours: a small tokenizer, enough to read a script by.
import { html, useEffect, useMemo, useRef } from '../lib.js';

const KEYWORDS = new Set('False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield match case'.split(' '));
const TOKEN = /(?<comment>#[^\n]*)|(?<string>[rbfuRBFU]{0,2}(?:"""[\s\S]*?(?:"""|(?![\s\S]))|'''[\s\S]*?(?:'''|(?![\s\S]))|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?))|(?<number>\b(?:0[xob][\da-fA-F_]+|\d[\d_]*\.?[\d_]*(?:e[+-]?\d+)?)\b|\.\d+)|(?<decorator>^[ \t]*@[\w.]+)|(?<word>[A-Za-z_]\w*)|(?<rest>[\s\S])/gmu;

/** `[[kind, text], ...]`; kind is null for plain text. */
export function tokenize(text) {
  const tokens = [];
  const add = (kind, part) => { const last = tokens.at(-1); if (last && last[0] === kind) last[1] += part; else tokens.push([kind, part]); };
  for (const match of text.matchAll(TOKEN)) {
    const { comment, string, number, decorator, word } = match.groups;
    if (comment) add('comment', comment); else if (string) add('string', string); else if (number) add('number', number); else if (decorator) add('decorator', decorator);
    else if (word) { const after = text.slice(match.index + word.length, match.index + word.length + 2); add(KEYWORDS.has(word) ? 'keyword' : /^\s?\(/.test(after) ? 'call' : null, word); } else add(null, match[0]);
  }
  return tokens;
}

/** `<${PythonCode} text=${code} />`; with `follow`, a line that changes comes into view and lights up. */
export function PythonCode({ text, numbers = true, follow = false }) {
  const tokens = useMemo(() => tokenize(text.replace(/\s+$/, '')), [text]);
  const lines = text.replace(/\s+$/, '').split('\n').length;
  const code = useRef(null), mark = useRef(null), before = useRef(text);
  useEffect(() => {
    const old = before.current.split('\n'), line = text.split('\n').findIndex((part, index) => part !== old[index]);
    before.current = text;
    if (!follow || line < 0) return;
    const { paddingTop, lineHeight } = getComputedStyle(code.current), height = parseFloat(lineHeight);
    Object.assign(mark.current.style, { top: `${parseFloat(paddingTop) + line * height}px`, height: `${height}px` });
    mark.current.getAnimations().forEach((animation) => animation.cancel());
    mark.current.animate({ opacity: [1, 1, 0] }, 2000);
    mark.current.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }, [text]);
  return html`<div class="python-code scroll" tabindex="0" aria-label="Python code">
    ${numbers && html`<pre class="line-numbers" aria-hidden="true">${Array.from({ length: lines }, (_, index) => index + 1).join('\n')}</pre>`}
    <pre class="lines" ref=${code}>${follow && html`<i class="changed-line" ref=${mark}></i>`}${tokens.map(([kind, part]) => (kind ? html`<span class=${`tok-${kind}`}>${part}</span>` : part))}</pre></div>`;
}
