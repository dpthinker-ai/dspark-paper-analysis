#!/usr/bin/env python3
# Build dspark-zh.html from dspark-zh.md, preserving math (KaTeX) and figures.
import re, html, markdown

md_text = open('dspark-zh.md', encoding='utf-8').read()

# 1) Protect math from markdown mangling. Display $$...$$ first, then inline $...$.
store = []
def stash(m, display):
    store.append((display, m.group(1)))
    return f"\n\nMATHSTASH{len(store)-1}ENDSTASH\n\n" if display else f"MATHSTASH{len(store)-1}ENDSTASH"

md_text = re.sub(r'\$\$(.+?)\$\$', lambda m: stash(m, True), md_text, flags=re.S)
md_text = re.sub(r'\$(.+?)\$', lambda m: stash(m, False), md_text, flags=re.S)

# 2) Convert markdown -> html
mdconv = markdown.Markdown(extensions=['tables', 'fenced_code', 'toc', 'attr_list', 'sane_lists'],
                           extension_configs={'toc': {'permalink': False}})
body = mdconv.convert(md_text)
toc_tokens = getattr(mdconv, 'toc_tokens', [])

# 3) Restore math with KaTeX delimiters \( \) inline, \[ \] display
def restore(m):
    idx = int(m.group(1)); display, tex = store[idx]
    tex = tex.strip()
    return f'\\[{tex}\\]' if display else f'\\({tex}\\)'
body = re.sub(r'MATHSTASH(\d+)ENDSTASH', restore, body)

# 4) Build a sidebar TOC from H2/H3
def build_toc(tokens):
    out = ['<ul>']
    for t in tokens:
        if t['level'] > 3:
            continue
        out.append(f'<li class="lv{t["level"]}"><a href="#{t["id"]}">{html.escape(t["name"])}</a></li>')
        if t.get('children'):
            for c in t['children']:
                if c['level'] <= 3:
                    out.append(f'<li class="lv{c["level"]}"><a href="#{c["id"]}">{html.escape(c["name"])}</a></li>')
    out.append('</ul>')
    return '\n'.join(out)
toc_html = build_toc(toc_tokens)

TEMPLATE = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>DSpark 论文完整中文译本</title>
<script>(function(){try{var t=localStorage.getItem('dspark-theme');if(t!=='light'&&t!=='dark'){t=window.matchMedia&&window.matchMedia('(prefers-color-scheme: light)').matches?'light':'dark';}document.documentElement.setAttribute('data-theme',t);}catch(e){document.documentElement.setAttribute('data-theme','dark');}})();</script>
<meta name="description" content="DSpark 论文（Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation）完整中文译本，保留原文图、表与参考文献。">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600;9..144,700&family=Noto+Serif+SC:wght@500;600;700&family=Noto+Sans+SC:wght@300;400;500;700&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css" crossorigin="anonymous">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js" crossorigin="anonymous"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/contrib/auto-render.min.js" crossorigin="anonymous"></script>
<link rel="stylesheet" href="assets/site.css">
<style>
.docwrap{max-width:1180px;margin:0 auto;padding:96px clamp(16px,4vw,40px) 40px;display:grid;grid-template-columns:236px minmax(0,1fr);gap:44px;align-items:start}
.toc{position:sticky;top:90px;max-height:calc(100vh-120px);overflow-y:auto;font-size:13px;border-right:1px solid var(--line);padding-right:18px}
.toc .th{font-family:var(--mono);font-size:11px;letter-spacing:2px;text-transform:uppercase;color:var(--spark);margin-bottom:12px}
.toc ul{list-style:none;margin:0;padding:0}
.toc li{margin:2px 0}
.toc li.lv3{padding-left:14px;font-size:12.5px}
.toc a{color:var(--ink-3);display:block;padding:3px 8px;border-radius:6px;line-height:1.4;transition:.15s}
.toc a:hover{color:var(--ink);background:var(--bg-3)}
.toc a.on{color:var(--spark);background:var(--bg-3)}
article{min-width:0;font-size:16px;line-height:1.85}
article h2{font-family:var(--serif);font-size:clamp(24px,3.4vw,34px);margin:52px 0 16px;padding-top:8px;scroll-margin-top:80px;border-top:1px solid var(--line)}
article h2:first-child{border-top:none;margin-top:0}
article h3{font-family:var(--serif);font-size:clamp(19px,2.4vw,23px);margin:34px 0 12px;color:var(--spark-soft);scroll-margin-top:80px}
article h4{font-size:16.5px;margin:22px 0 8px;color:var(--ink)}
article p{color:var(--ink-2);margin:14px 0}
article strong{color:var(--ink);font-weight:700}
article em{color:var(--spark-soft);font-style:normal}
article a{color:var(--flow)}
article ul,article ol{color:var(--ink-2);padding-left:24px}
article li{margin:7px 0}
article blockquote{border-left:3px solid var(--flow);background:linear-gradient(110deg,rgba(70,212,230,.06),transparent 60%);margin:18px 0;padding:12px 20px;border-radius:0 10px 10px 0;color:var(--ink-2);font-size:14.5px}
article code{font-family:var(--mono);font-size:.88em;background:var(--bg-3);padding:.12em .4em;border-radius:5px;color:var(--flow);border:1px solid var(--line)}
article pre{background:var(--bg-1);border:1px solid var(--line-2);border-radius:12px;padding:18px 20px;overflow-x:auto;font-size:13px;line-height:1.7;margin:18px 0}
article pre code{background:none;border:none;color:var(--ink-2);padding:0;font-size:13px}
article img{display:block;max-width:100%;margin:22px auto 8px;background:#fff;padding:14px;border-radius:12px;border:1px solid var(--line-2);box-shadow:var(--shadow)}
article img+p{text-align:center;font-size:13.5px;color:var(--ink-3);margin-top:0}
article table{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0;display:block;overflow-x:auto}
article thead th{font-family:var(--mono);font-weight:600;font-size:12px;color:var(--ink-3);text-transform:uppercase;letter-spacing:.4px;border-bottom:1px solid var(--line-2);padding:9px 10px;white-space:nowrap;background:var(--bg-2)}
article tbody td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:center}
article tbody tr:hover{background:var(--bg-2)}
article .katex-display{margin:18px 0;overflow-x:auto;overflow-y:hidden;padding:4px 0}
article hr{border:none;border-top:1px solid var(--line);margin:36px 0}
article ol[start]{margin-top:8px}
.refs-list li{font-size:12.5px;color:var(--ink-3);font-family:var(--mono);line-height:1.6;margin:8px 0;word-break:break-word}
@media(max-width:900px){.docwrap{grid-template-columns:1fr;gap:0}.toc{display:none}}
</style>
</head>
<body>
<div id="progress"></div>
<nav>
  <div class="brand">D<b>Spark</b><span style="color:var(--ink-3);font-weight:400">中文译本</span></div>
  <div class="spacer"></div>
  <div class="links">
    <a href="index.html">图文精读</a>
    <a href="litert.html">端侧迁移</a>
    <a href="dspark-zh.md">Markdown ↓</a>
  </div>
  <button class="themebtn" id="themeBtn" aria-label="切换深色/浅色主题" title="切换深色/浅色主题">
    <svg class="moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>
    <svg class="sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4.5"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M19.1 4.9l-1.4 1.4M6.3 17.7l-1.4 1.4"/></svg>
  </button>
</nav>
<div class="docwrap">
  <aside class="toc"><div class="th">目录</div>__TOC__</aside>
  <article id="article">
__BODY__
  </article>
</div>
<script>
const prog=document.getElementById('progress');
const tlinks=[...document.querySelectorAll('.toc a')];
const heads=tlinks.map(a=>document.getElementById(a.getAttribute('href').slice(1)));
function onScroll(){const h=document.documentElement;prog.style.width=(h.scrollTop/(h.scrollHeight-h.clientHeight)*100)+'%';let idx=-1;heads.forEach((s,i)=>{if(s&&s.getBoundingClientRect().top<=120)idx=i;});tlinks.forEach((a,i)=>a.classList.toggle('on',i===idx));}
document.addEventListener('scroll',onScroll,{passive:true});onScroll();
function render(){if(!window.renderMathInElement)return setTimeout(render,120);renderMathInElement(document.getElementById('article'),{delimiters:[{left:'\\\\[',right:'\\\\]',display:true},{left:'\\\\(',right:'\\\\)',display:false}],throwOnError:false});}
window.addEventListener('DOMContentLoaded',()=>{render();const b=document.getElementById('themeBtn');if(b)b.addEventListener('click',()=>{const c=document.documentElement.getAttribute('data-theme')==='light'?'light':'dark';const n=c==='light'?'dark':'light';document.documentElement.setAttribute('data-theme',n);try{localStorage.setItem('dspark-theme',n);}catch(e){}});});
</script>
</body>
</html>'''

# mark references list for styling: the last <ol> after "参考文献"
# add class to the final ordered list
body = body.rsplit('<ol>', 1)
if len(body) == 2:
    body = body[0] + '<ol class="refs-list">' + body[1]
else:
    body = body[0]

out = TEMPLATE.replace('__TOC__', toc_html).replace('__BODY__', body)
open('dspark-zh.html', 'w', encoding='utf-8').write(out)
print('wrote dspark-zh.html:', len(out), 'bytes;  toc items:', toc_html.count('<li'))
print('math spans restored:', out.count('\\(') + out.count('\\['))
print('figures:', out.count('assets/figures/'))
print('tables:', out.count('<table>'))
