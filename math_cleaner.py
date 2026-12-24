import re
from functools import lru_cache
from pylatexenc.latexwalker import get_default_latex_context_db

LATEX_DB=get_default_latex_context_db()
EXTRA_MACROS={
    "mathbb","mathcal","mathbf","mathrm","mathit","mathsf","mathtt","mathfrak","mathscr",
    "operatorname","DeclareMathOperator","boldsymbol","bm","text","mbox","textit","textbf","textrm",
    "longrightarrow","longleftarrow","Longrightarrow","Longleftarrow","longleftrightarrow","Longleftrightarrow","longmapsto",
    "xrightarrow","xleftarrow","xRightarrow","xLeftarrow","xleftrightarrow","xLeftrightarrow","xhookrightarrow","xhookleftarrow","xmapsto",
    "bigl","bigr","bigm","Bigl","Bigr","Bigm","biggl","biggr","biggm","Biggl","Biggr","Biggm",
    "widehat","widetilde","subseteq","supseteq","varepsilon","varphi","vartheta","notin","implies","iff"
}

@lru_cache(maxsize=None)
def _is_valid_macro(name:str)->bool:
    return name in EXTRA_MACROS or LATEX_DB.get_macro_spec(name) is not None

SPLITTABLE_PREFIXES={
    "long","left","right","Left","Right","map","math",
    "over","under","wide","sub","sup","var","for","app"
}

GLUE_PRONE_MACROS=tuple(sorted((
    "displaystyle","textstyle","scriptstyle","scriptscriptstyle",
    "quad","qquad","left","right","big","Big","bigg","Bigg","limits","nolimits"
),key=len,reverse=True))

SPLIT_MACRO_RE=re.compile(r"\\([a-zA-Z]+)\s+\\?([a-zA-Z]{2,})(?![a-zA-Z])")
GLUED_MACRO_RE=re.compile(r"\\([a-zA-Z]{3,})(?!\s*\{)")
FONT_STRIP_RE=re.compile(r"\\(mathrm|mathit|mathbf|mathsf|mathtt)\s*\{")
TEXT_WRAP_RE=re.compile(r"\\(text|mbox|textit|textbf|textrm)\s*\{")

def _is_escaped(s:str,idx:int)->bool:
    bs=0
    j=idx-1
    while j>=0 and s[j]=="\\":
        bs+=1
        j-=1
    return bs%2==1

def _find_matching_brace(s:str,open_idx:int)->int:
    depth=0
    for i in range(open_idx,len(s)):
        if s[i]=="{" and not _is_escaped(s,i):
            depth+=1
        elif s[i]=="}" and not _is_escaped(s,i):
            depth-=1
            if depth==0:
                return i
    return -1

def strip_font_commands(latex:str)->str:
    latex=re.sub(r"\\(?:un)?boldmath\b\s*","",latex)
    for pat,keep_cmd in ((TEXT_WRAP_RE,True),(FONT_STRIP_RE,False)):
        pos=0
        while match:=pat.search(latex,pos):
            start,b_start=match.start(),match.end()-1
            end=_find_matching_brace(latex,b_start)
            if end==-1:
                latex=latex[:start]+latex[b_start+1:].replace("$","")
                break
            inner=latex[b_start+1:end].replace("$","")
            if keep_cmd:
                prefix=latex[start:b_start+1]
                inner=inner.strip()
                latex=latex[:start]+f"{prefix}{inner}}}"+latex[end+1:]
                pos=start+len(prefix)
            else:
                latex=latex[:start]+inner+latex[end+1:]
                pos=start
    return latex

def _merge_if_valid_macro(match:re.Match)->str:
    cmd1,cmd2=match.group(1),match.group(2)
    combined=cmd1+cmd2
    if _is_valid_macro(combined) and (not _is_valid_macro(cmd1) or cmd1 in SPLITTABLE_PREFIXES):
        return f"\\{combined}"
    return match.group(0)

def _split_if_glued_macro(match:re.Match)->str:
    word=match.group(1)
    if _is_valid_macro(word):
        return f"\\{word}"
    for prefix in GLUE_PRONE_MACROS:
        if word.startswith(prefix) and len(word)>len(prefix):
            return f"\\{prefix} {word[len(prefix):]}"
    camel_match=re.match(r"^([a-z]{2,})([A-Z].*)$",word)
    if camel_match and _is_valid_macro(camel_match.group(1)):
        return f"\\{camel_match.group(1)} {camel_match.group(2)}"
    return f"\\{word}"

def clean_math_whitespaces(latex:str)->str:
    latex=re.sub(r"\s+"," ",latex).strip()
    latex=re.sub(r"\\ldot\s+s(?![a-zA-Z])",r"\\ldots",latex)

    prev=None
    while prev!=latex:
        prev=latex
        latex=SPLIT_MACRO_RE.sub(_merge_if_valid_macro,latex)

    latex=GLUED_MACRO_RE.sub(_split_if_glued_macro,latex)
    latex=re.sub(r"\s*([_^])\s*",r"\1",latex)
    latex=re.sub(r"(\\[a-zA-Z]+)\s+\{",r"\1{",latex)
    latex=re.sub(r"([\(\[\{])\s+",r"\1",latex)
    latex=re.sub(r"\s+([\)\]\}])",r"\1",latex)
    latex=re.sub(r"\s+([,;:])",r"\1",latex)
    latex=re.sub(r"(?<!\\)(?<![<>!:=+])\s*([=<>])\s*(?![=<>])",r" \1 ",latex)
    latex=re.sub(r"(?<!\\)(?<![<>!:=+,\(\[\{])\s*\+\s*(?!\+)",r" + ",latex)
    latex=re.sub(r"([,\(\[\{])\s*\+\s*",r"\1+",latex)
    return re.sub(r"\s+"," ",latex).strip()

FONT_SWITCH_RE=re.compile(r"\\(it|bf|rm|sf|tt)\s+([a-zA-Z0-9_+\-=<>!*()]+)")

@lru_cache(maxsize=50_000) 
def clean_latex(latex:str)->str:
    latex=FONT_SWITCH_RE.sub(r"\2",strip_font_commands(latex))
    return clean_math_whitespaces(latex)
