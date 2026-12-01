import arxiv
from pathlib import Path
import re
import requests
from bs4 import BeautifulSoup, Comment, NavigableString, ProcessingInstruction
import time
import unicodedata

SPLIT_COMMANDS=[
    (r"\\right\s+arrow", r"\\rightarrow"),
    (r"\\left\s+arrow", r"\\leftarrow"),
    (r"\\Right\s+arrow", r"\\Rightarrow"),
    (r"\\Left\s+arrow", r"\\Leftarrow"),
    (r"\\long\s+rightarrow", r"\\longrightarrow"),
    (r"\\long\s+leftarrow", r"\\longleftarrow"),
    (r"\\map\s+sto", r"\\mapsto"),
    (r"\\math\s+bb", r"\\mathbb"),
    (r"\\math\s+cal", r"\\mathcal"),
    (r"\\math\s+bf", r"\\mathbf"),
    (r"\\math\s+rm", r"\\mathrm"),
    (r"\\math\s+it", r"\\mathit"),
    (r"\\over\s+line", r"\\overline"),
    (r"\\under\s+line", r"\\underline"),
    (r"\\ldot\s+s", r"\\ldots"),
    (r"\\left\s+rightarrow", r"\\leftrightarrow"),
    (r"\\Left\s+rightarrow", r"\\Leftrightarrow"),
    (r"\\long\s+Rightarrow", r"\\Longrightarrow"),
    (r"\\long\s+Leftarrow", r"\\Longleftarrow"),
    (r"\\long\s+leftrightarrow", r"\\longleftrightarrow"),
    (r"\\long\s+Leftrightarrow", r"\\Longleftrightarrow"),
    (r"\\long\s+mapsto", r"\\longmapsto"),
    (r"\\math\s+sf", r"\\mathsf"),
    (r"\\math\s+tt", r"\\mathtt"),
    (r"\\math\s+frak", r"\\mathfrak"),
    (r"\\math\s+scr", r"\\mathscr"),
    (r"\\over\s+brace", r"\\overbrace"),
    (r"\\under\s+brace", r"\\underbrace"),
    (r"\\over\s+set", r"\\overset"),
    (r"\\under\s+set", r"\\underset"),
    (r"\\wide\s+hat", r"\\widehat"),
    (r"\\wide\s+tilde", r"\\widetilde"),
    (r"\\sub\s+set", r"\\subset"),
    (r"\\sub\s+seteq", r"\\subseteq"),
    (r"\\sup\s+set", r"\\supset"),
    (r"\\sup\s+seteq", r"\\supseteq"),
    (r"\\in\s+fty", r"\\infty"),
    (r"\\for\s+all", r"\\forall"),
    (r"\\app\s+rox", r"\\approx"),
    (r"\\var\s+epsilon", r"\\varepsilon"),
    (r"\\var\s+phi", r"\\varphi"),
    (r"\\var\s+theta", r"\\vartheta"),
    ]

GLUED_STYLE_RE=re.compile(r"\\(displaystyle|textstyle|scriptstyle|scriptscriptstyle|quad|qquad)(?=[a-zA-Z])")

LIGATURE_AND_UNICODE_DICTIONARY={
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
    "\u0132": "ij",
    "\u0133": "ij",
    "\u0152": "oe",
    "\u0153": "oe",
    "\u00e6": "ae",
    "\u00c6": "ae",
    "\u2212": "-",
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2215": "/",
    "\u201c": "\"",
    "\u201d": "\"",
    "\u2018": "'",
    "\u2019": "'",
    "\u2026": "...",
    "\u2217": "",
    "\u2020": "",
    "\u2021": "",
    "\xa0": " ",
    "\u2000": " ",
    "\u2001": " ",
    "\u2002": " ",
    "\u2003": " ",
    "\u2004": " ",
    "\u2005": " ",
    "\u2006": " ",
    "\u2007": " ",
    "\u2008": " ",
    "\u2009": " ",
    "\u200a": " ",
    "\u202f": " ",
    "\u200b": "",
    "\u00ad": "",
    }


def clean_paper_text(text: str)->str:
    text=text.replace("\r", "").replace("\u200b", "").replace("\u200c", "").replace("\u200d", "").replace("\u00ad", "")
    paragraphs=[]
    for block in text.split("\n\n"):
        block=re.sub(r"\s+", " ", block).strip()
        if not block:
            continue
        block=re.sub(r'\s*\[cite\]\s*', ' [cite] ', block)
        block=re.sub(r'([\(\[\{])\s+', r'\1', block)
        block=re.sub(r'\s+([\)\]\}])', r'\1', block)
        block=re.sub(r'\s+([,\.\?!;:])', r'\1', block)
        # Only collapse spaces immediately inside quotes when the quote isn't joining two separate quoted spans
        block=re.sub(r'(?<![\w"\'])\"\s+([^"\n]+?)\s+\"(?![\w"\'])', r'"\1"', block)
        block=re.sub(r'([a-zA-Z])-\s+([a-zA-Z])', r'\1-\2', block)
        block=re.sub(r' {2,}', ' ', block).strip()
        paragraphs.append(block)
    return "\n\n".join(paragraphs).strip()


def _find_matching_brace(s: str, open_idx: int)->int:
    depth=0
    i=open_idx
    while i<len(s):
        if s[i]=="\\" and i+1<len(s) and s[i+1] in ("{", "}", "\\"):
            i+=2
            continue
        if s[i]=="{":
            depth+=1
        elif s[i]=="}":
            depth-=1
            if depth==0:
                return i
        i+=1
    return -1


def strip_font_commands(latex: str)->str:
    latex=re.sub(r'\\(?:un)?boldmath\b\s*', '', latex)
    txt_pat=re.compile(r'\\(text|mbox|textit|textbf|textrm)\s*\{')
    pos=0
    while True:
        m=txt_pat.search(latex, pos)
        if not m:
            break
        b_start=m.end()-1
        end=_find_matching_brace(latex, b_start)
        if end!=-1:
            inner=latex[b_start+1:end].replace("$", "").strip()
            latex=latex[:b_start+1]+inner+latex[end:]
            pos=b_start+len(inner)+2
        else:
            latex=latex[:m.start()]+latex[b_start+1:].replace("$", "")
            break

    pattern=re.compile(r'\\(mathrm|mathit|mathbf|mathsf|mathtt)\s*\{')
    while True:
        match=pattern.search(latex)
        if not match:
            break
        start, brace_start=match.start(), match.end()-1
        end=_find_matching_brace(latex, brace_start)
        if end!=-1:
            latex=latex[:start]+latex[brace_start+1:end]+latex[end+1:]
        else:
            latex=latex[:start]+latex[brace_start+1:]
    return latex


def clean_math_whitespaces(latex: str)->str:
    latex=re.sub(r"\s+", " ", latex).strip()
    for pat, repl in SPLIT_COMMANDS:
        latex=re.sub(pat+r"(?![a-zA-Z])", repl, latex)
    latex=GLUED_STYLE_RE.sub(r"\\\1 ", latex)
    return latex


def clean_math_output(soup):
    for gfx in soup.find_all(["svg","picture"]):
        gfx.decompose()
    for gfx in soup.find_all(class_=re.compile(r"ltx_picture|ltx_svg|tikz|pgf", re.IGNORECASE)):
        gfx.decompose()
    for hidden_span in soup.find_all(class_=re.compile("ltx_visually_hidden|ltx_role_presentation", re.IGNORECASE)):
        hidden_span.decompose()

    math_tags=list(soup.find_all(["math", "span", "div"], class_=re.compile(r"ltx_math|ltx_Math", re.IGNORECASE)))
    math_tags.sort(key=lambda x: len(list(x.parents)), reverse=True)
    replaced_nodes=[]

    for math_tag in math_tags:
        if not math_tag.parent:
            continue
        if any(prev in math_tag.descendants for prev in replaced_nodes):
            continue

        latex_annotation=math_tag.find("annotation", {"encoding": "application/x-tex"})
        if latex_annotation:
            raw_latex=latex_annotation.get_text(strip=True)
            if not any(c in raw_latex for c in r"\^_=") and len(re.findall(r"[a-zA-Z]{3,}", raw_latex))>=4 and len(raw_latex)>35:
                clean_prose=re.sub(r"\s+", " ", raw_latex).strip()
                math_tag.replace_with(f" {clean_prose} ")
                replaced_nodes.append(math_tag)
                continue
            raw_latex=strip_font_commands(raw_latex)
            raw_latex=re.sub(r'\\(it|bf|rm|sf|tt)\s+([a-zA-Z0-9_+\-=<>!*()]+)', r'\2', raw_latex)
            raw_latex=clean_math_whitespaces(raw_latex)
            math_tag.replace_with(f"${raw_latex}$")
            replaced_nodes.append(math_tag)
        else:
            fallback_text=re.sub(r"\s+", " ", math_tag.get_text(separator=" ", strip=True)).strip()
            if not fallback_text or "lx@" in fallback_text or "lxSVG" in fallback_text:
                math_tag.decompose()
            elif fallback_text.startswith("$") and fallback_text.endswith("$"):
                math_tag.replace_with(fallback_text)
                replaced_nodes.append(math_tag)
            elif not any(c in fallback_text for c in r"\^_=") and len(re.findall(r"[a-zA-Z]{3,}", fallback_text))>=4:
                math_tag.replace_with(fallback_text)
                replaced_nodes.append(math_tag)
            else:
                math_tag.replace_with(f"${fallback_text}$")
                replaced_nodes.append(math_tag)
    return soup


def normalize_metadata(text:str)->str:
    text=unicodedata.normalize("NFKC",text).lower()
    text=re.sub(r"\s+"," ",text).strip()
    parts=re.split(r"(\$\$.*?\$\$|(?<!\\)\$(?!\$).*?(?<!\\)\$)", text, flags=re.DOTALL)
    for i in range(0, len(parts), 2):
        seg=re.sub(r"\{\\(?:bf|it|rm|sf|tt)\s+([^{}]+)\}", r"\1", parts[i])
        seg=re.sub(r"\\(?:emph|textbf|textit|textrm|underline)\{([^{}]+)\}", r"\1", seg)
        parts[i]=seg.replace("``", '"').replace("''", '"')
    return "".join(parts)


def _is_non_prose_node(node)->bool:
    if type(node) is not NavigableString:
        return True
    if isinstance(node, (Comment, ProcessingInstruction)):
        return True
    for parent in node.parents:
        if parent.name in ["math", "annotation", "script", "style"]:
            return True
        classes=parent.get("class",[])
        if classes and any(re.search(r"ltx_math|ltx_displaymath",str(cls),re.IGNORECASE) for cls in classes):
            return True
    return False


def process_prose_nodes(container_nodes):
    for node in container_nodes.find_all(string=True):
        if _is_non_prose_node(node):
            continue

        orignal_text=node.string
        if orignal_text:
            cleaned_text=unicodedata.normalize("NFKC", orignal_text)
            for unicode_char,replacements in LIGATURE_AND_UNICODE_DICTIONARY.items():
                cleaned_text=cleaned_text.replace(unicode_char,replacements)
            node.replace_with(cleaned_text.lower())


def _fetch_ar5iv_html(session: requests.Session, ar5iv_url: str, clean_arxiv_id: str, max_retries: int=3):
    for attempt in range(max_retries):
        response=session.get(ar5iv_url,timeout=30)
        if response.status_code in (429, 500, 502, 503, 504):
            wait_s=15*(attempt+1)
            print(f"HTTP {response.status_code} ON {clean_arxiv_id}--RETRY {attempt+1}/{max_retries} IN {wait_s}s")
            time.sleep(wait_s)
            continue
        if not response.encoding:
            response.encoding="utf-8"
        return response
    return response


def download_txt_arxiv(download_dir:Path,query:str="cat:cs.LG AND 'neural networks'",max_results:int=30)->int:
    download_dir.mkdir(parents=True,exist_ok=True)
    quarantine_dir=download_dir.parent/"arxiv_texts_quarantine"
    quarantine_dir.mkdir(parents=True,exist_ok=True)

    client=arxiv.Client()
    search_query=arxiv.Search(
        query=query,
        max_results=5000,
        sort_by=arxiv.SortCriterion.Relevance
    )

    download_count=0
    display_eq_classes={"ltx_eqn_block","ltx_equation","ltx_equationgroup","ltx_eqn_row","ltx_displaymath"}
    try:
        with requests.Session() as session:
            session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ResearchScript/1.0"})
            for paper in client.results(search_query):
                if download_count>=max_results:
                    break
                raw_id=paper.entry_id.split("/abs/")[-1]
                clean_arxiv_id=re.sub(r"v\d+$", "", raw_id)
                safe_id=clean_arxiv_id.replace("/", "_")
                filename=f"{safe_id}.txt"
                filepath=download_dir/filename
                filepath.parent.mkdir(parents=True,exist_ok=True)
                q_filepath=quarantine_dir/filename
                q_filepath.parent.mkdir(parents=True,exist_ok=True)

                if q_filepath.exists():
                    print(f"ALREADY QUARANTINED--{paper.title}")
                    continue

                if filepath.exists():
                    if filepath.stat().st_size>1:
                        print(f"FILE ALREADY EXISTS--{paper.title}")
                        continue
                    else:
                        print(f"FOUND CORRUPT FILE. DELETING AND RETRYING--{paper.title}")
                        filepath.unlink()

                ar5iv_url="https://ar5iv.labs.arxiv.org/html/"+clean_arxiv_id

                try:
                    response=_fetch_ar5iv_html(session, ar5iv_url, clean_arxiv_id)

                    if response.status_code==200:
                        soup=BeautifulSoup(response.text,"html.parser")
                        document_container=soup.find(class_="ltx_document")
                        if document_container:

                            for cite_node in document_container.find_all(class_="ltx_cite"):
                                cite_node.replace_with(" [cite] ")

                            for tag_node in document_container.find_all(class_="ltx_tag"):
                                parent=tag_node.parent
                                if parent and parent.has_attr("class"):
                                    if any("eqno" in cls for cls in parent["class"]):
                                        tag_node.decompose()

                            for junk in document_container.find_all(
                                class_=[
                                    "ltx_author", "ltx_authors", "ltx_role_affiliation", "ltx_email",
                                    "ltx_orcid", "ltx_abstract", "ltx_classification", "ltx_bibliography",
                                    "ltx_acknowledgement", "ltx_acknowledgments",
                                    "ltx_running_head", "ltx_pagination", "ltx_page_number",
                                    "ltx_history", "ltx_copyright", "ltx_note", "ltx_notes", "ltx_footnote",
                                    "ltx_float"
                                ]
                            ):
                                junk.decompose()

                            for table_node in document_container.find_all(class_=["ltx_table","ltx_tabular"]):
                                does_equation_exist=False
                                for descendant in table_node.find_all(class_=True):
                                    if any("eqn_row" in cls for cls in descendant["class"]):
                                        does_equation_exist=True
                                        break

                                if not does_equation_exist:
                                    table_node.decompose()

                            process_prose_nodes(document_container)
                            clean_math_output(document_container)

                            target_classes=[
                                "ltx_p",
                                "ltx_eqn_block",
                                "ltx_equation",
                                "ltx_equationgroup",
                                "ltx_eqn_row",
                                "ltx_displaymath",
                                "ltx_proof",
                                "ltx_title_section",
                                "ltx_title_subsection",
                                "ltx_title_subsubsection",
                            ]

                            content_elements=document_container.find_all(class_=target_classes)
                            content_set={id(el) for el in content_elements}
                            filtered_elements=[
                                el
                                for el in content_elements
                                if not any(id(parent) in content_set for parent in el.parents)
                            ]

                            text_blocks=[]
                            last_text=None
                            for el in filtered_elements:
                                el_classes=set(el.get("class", []))
                                sep=" " if "ltx_proof" in el_classes else ""
                                text=el.get_text(separator=sep).strip()
                                if not text:
                                    continue

                                if el_classes & display_eq_classes:
                                    formatted_block=f"[eq] {text}"
                                elif "ltx_proof" in el_classes:
                                    cleaned_proof=re.sub(r"^proof[\.\:\s]+", "", text, flags=re.IGNORECASE)
                                    formatted_block=f"[proof] {cleaned_proof}"
                                elif "ltx_title_section" in el_classes:
                                    formatted_block=f"[section] {text}"
                                else:
                                    formatted_block=text

                                if formatted_block!=last_text:
                                    text_blocks.append(formatted_block)
                                    last_text=formatted_block

                            full_paper="\n\n".join(text_blocks)
                        else:
                            full_paper=""
                            text_blocks=[]

                        full_paper=clean_paper_text(full_paper)

                        section_count=sum(1 for b in text_blocks if b.startswith("[section]"))
                        body_no_urls=re.sub(r"https?://\S+", "", full_paper)
                        quarantine_reason=None

                        if any(m in full_paper for m in ("lx@", "lxSVG", "\\pgf")):
                            quarantine_reason="figure_or_latemxl_code"
                        elif len(full_paper.strip())<=1500 or section_count<2 or len(text_blocks)<8:
                            quarantine_reason=f"partial_conversion(len={len(full_paper)},sec={section_count},blk={len(text_blocks)})"
                        elif len(re.findall(r"\b[a-zA-Z]{25,}\b", body_no_urls))>=2 or re.search(r"\\(?:text|mbox|textit)\{([^\s}]{20,})\}", full_paper):
                            quarantine_reason="squished_text"

                        if quarantine_reason:
                            print(f"QUARANTINED ({quarantine_reason})--{paper.title}")
                            with open(q_filepath, "w", encoding="utf-8", newline="\n") as qf:
                                qf.write(
                                    f"[quarantine_reason] {quarantine_reason}\n"
                                    f"[title] {normalize_metadata(paper.title)}\n"
                                    f"[abstract] {normalize_metadata(paper.summary)}\n"
                                    f"[body] {full_paper}\n\n"
                                )
                            time.sleep(2)
                            continue

                        file_content=(
                            f"[title] {normalize_metadata(paper.title)}\n"
                            f"[abstract] {normalize_metadata(paper.summary)}\n"
                            f"[body] {full_paper}\n\n")

                        tmp_path=filepath.with_suffix(".tmp")
                        with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
                            f.write(file_content)
                        tmp_path.replace(filepath)

                        if filepath.stat().st_size>1:
                            print(f"SUCCESS--DOWNLOADED {paper.title}")
                            download_count+=1
                        else:
                            filepath.unlink()
                    else:
                        print(f"FAILED TO DOWNLOAD (STATUS CODE--{response.status_code})")
                        if filepath.exists():
                            filepath.unlink()

                    time.sleep(2)

                except Exception as e:
                    print(f"ERROR DOWNLOADING PAPER--{e}")
                    if filepath.exists() and filepath.stat().st_size<=1:
                        filepath.unlink()
    except Exception as e:
        print(f"ERROR OCCURRED-- {e}")

    return download_count


if __name__=="__main__":
    target_directory=Path(__file__).parent/"dataset"/"arxiv_texts"
    query_string=(
    '(cat:cs.LG OR cat:cs.NE OR cat:stat.ML) AND '
    '("neural network" OR "deep learning" OR "backpropagation" OR "transformer" OR '
    '"attention mechanism" OR "gradient descent" OR "layer normalization" OR "activation function") '
    'ANDNOT ("clinical" OR "survey" OR "medical" OR "forecasting")'
    )

    input("INTERNET CONNECTION IS REQUIRED FOR THIS STEP\n PRESS ENTER TO CONTINUE--")
    while True:
        user_input=input("\nHOW MANY PAPERS DO YOU WANT TO DOWNLOAD?\n")
        try:
            num_papers=int(user_input)
            if num_papers>0:
                break
            else:
                print("INVALID INPUT.")
        except ValueError:
            print("INVALID INPUT")
    total_download=download_txt_arxiv(target_directory,query=query_string,max_results=num_papers)