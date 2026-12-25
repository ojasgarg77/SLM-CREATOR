import arxiv
from pathlib import Path
import re
import requests
from bs4 import BeautifulSoup,NavigableString
import time
import unicodedata
from math_cleaner import clean_latex
from itertools import islice

UNICODE_TABLE=str.maketrans({
    "\u0152":"OE","\u0153":"oe","\u00e6":"ae","\u00c6":"AE",
    "\u2212":"-","\u2010":"-","\u2012":"-","\u2013":"-","\u2014":"-",
    "\u2215":"/","\u201c":'"',"\u201d":'"',"\u2018":"'","\u2019":"'",
    "\u2217":"","\u2020":"","\u2021":"","\u200b":"","\u00ad":"",
})

DISPLAY_EQ_CLASSES={"ltx_eqn_block","ltx_equation","ltx_equationgroup","ltx_eqn_row","ltx_displaymath"}
HEADING_CLASSES=["ltx_title_section","ltx_title_subsection","ltx_title_subsubsection"]
TARGET_CLASSES=["ltx_p","ltx_proof",*DISPLAY_EQ_CLASSES,*HEADING_CLASSES]
JUNK_CLASSES=[
    "ltx_author","ltx_authors","ltx_role_affiliation","ltx_email",
    "ltx_orcid","ltx_abstract","ltx_classification","ltx_bibliography",
    "ltx_acknowledgement","ltx_acknowledgments",
    "ltx_running_head","ltx_pagination","ltx_page_number",
    "ltx_history","ltx_copyright","ltx_note","ltx_notes","ltx_footnote",
    "ltx_float",
]
REQUEST_GAP_S=2

BOILERPLATE_RUN_RE=re.compile(r"([^\w\s$])([ \t]*\1){9,}")

def collapse_boilerplate_runs(text:str)->str:
    return BOILERPLATE_RUN_RE.sub(r"\1\2",text)

def clean_paper_text(text: str) -> str:
    text = text.replace("\r", "").replace("\u200b", "").replace("\u200c", "").replace("\u200d", "").replace("\u00ad", "")
    paragraphs = []
    for block in text.split("\n\n"):
        block = re.sub(r"\s+", " ", block).strip()
        if not block:
            continue
        block = re.sub(r'\s*\[cite\]\s*', ' [cite] ', block)
        block = re.sub(r'([\(\[\{])\s+', r'\1', block)
        block = re.sub(r'\s+([\)\]\}])', r'\1', block)
        block = re.sub(r'\s+([,\.\?!;:])', r'\1', block)
        block = re.sub(r'(?<![\w"\'])\"\s+([^"\n]+?)\s+\"(?![\w"\'])', r'"\1"', block)
        block = re.sub(r'([a-zA-Z])-\s+([a-zA-Z])', r'\1-\2', block)
        block = re.sub(r' {2,}', ' ', block).strip()
        paragraphs.append(block)
    return collapse_boilerplate_runs("\n\n".join(paragraphs).strip())

def clean_math_output(soup):
    for gfx in soup.find_all(["svg","picture"]):
        gfx.decompose()
    for gfx in soup.find_all(class_=re.compile(r"ltx_picture|ltx_svg|tikz|pgf",re.IGNORECASE)):
        gfx.decompose()
    for hidden_span in soup.find_all(class_=re.compile("ltx_visually_hidden|ltx_role_presentation",re.IGNORECASE)):
        hidden_span.decompose()

    math_tags=list(soup.find_all(["math","span","div"],class_=re.compile(r"ltx_math|ltx_Math",re.IGNORECASE)))
    math_tags.sort(key=lambda x:len(list(x.parents)),reverse=True)

    for math_tag in math_tags:
        if not math_tag.parent:
            continue

        latex_annotation=math_tag.find("annotation",{"encoding":"application/x-tex"})
        if latex_annotation:
            raw_latex=latex_annotation.get_text(strip=True)
            if not any(c in raw_latex for c in r"\^_=") and len(re.findall(r"[a-zA-Z]{3,}",raw_latex))>=4 and len(raw_latex)>35:
                clean_prose=re.sub(r"\s+"," ",raw_latex).strip()
                math_tag.replace_with(f" {clean_prose} ")
                continue
            math_tag.replace_with(f"${clean_latex(raw_latex)}$")
        else:
            fallback_text=re.sub(r"\s+"," ",math_tag.get_text(separator=" ",strip=True)).strip()

            if not fallback_text or "lx@" in fallback_text or "lxSVG" in fallback_text:
                math_tag.decompose()

            elif (fallback_text.startswith("$") and fallback_text.endswith("$")) or (
                    not any(c in fallback_text for c in r"\^_=") and len(re.findall(r"[a-zA-Z]{3,}",fallback_text))>=4):
                math_tag.replace_with(fallback_text)
            else:
                math_tag.replace_with(f"${fallback_text}$")
    return soup


def normalize_metadata(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(\$\$.*?\$\$|(?<!\\)\$(?!\$|\s)(?!\d+(?:[.,]\d+)*\s*\$).*?(?<!\\|\s)\$)", text, flags=re.DOTALL)
    
    for i in range(0, len(parts), 2):
        seg = re.sub(r"\{\\(?:bf|it|rm|sf|tt)\s+([^{}]+)\}", r"\1", parts[i])
        seg = re.sub(r"\\(?:emph|textbf|textit|textrm|underline)\{([^{}]+)\}", r"\1", seg)
        parts[i] = seg.replace("``", '"').replace("''", '"')
    return collapse_boilerplate_runs("".join(parts))


def _inside_math_or_script(tag)->bool:
    for node in (tag,*tag.parents):
        if node.name in ("math","annotation","script","style"):
            return True
        if any(re.search(r"ltx_math|ltx_displaymath",str(cls),re.IGNORECASE) for cls in node.get("class",[])):
            return True
    return False


def process_prose_nodes(container):
    skip_cache={}
    for node in container.find_all(string=True):
        if type(node) is not NavigableString or node.isascii():
            continue
        key=id(node.parent)
        if key not in skip_cache:
            skip_cache[key]=_inside_math_or_script(node.parent)
        if skip_cache[key]:
            continue
        cleaned=unicodedata.normalize("NFKC",node).translate(UNICODE_TABLE)
        if cleaned!=node:
            node.replace_with(cleaned)


def _fetch_ar5iv_html(session:requests.Session,ar5iv_url:str,clean_arxiv_id:str,max_retries:int=3):
    response=None
    for attempt in range(max_retries):
        try:
            response=session.get(ar5iv_url,timeout=30)
        except requests.RequestException as e:
            if attempt<max_retries-1:
                wait_s=15*(attempt+1)
                print(f"REQUEST ERROR ({e}) ON {clean_arxiv_id}--RETRY {attempt+1}/{max_retries} IN {wait_s}s")
                time.sleep(wait_s)
            continue
        if response.status_code in (429,500,502,503,504):
            if attempt<max_retries-1:
                wait_s=15*(attempt+1)
                print(f"HTTP {response.status_code} ON {clean_arxiv_id}--RETRY {attempt+1}/{max_retries} IN {wait_s}s")
                time.sleep(wait_s)
            continue
        if not response.encoding:
            response.encoding="utf-8"
        return response
    return response


def extract_paper(html:str):
    document=BeautifulSoup(html,"html.parser").find(class_="ltx_document")
    if not document:
        return "",0,0

    for cite_node in document.find_all(class_="ltx_cite"):
        cite_node.replace_with(" [cite] ")

    for tag_node in document.find_all(class_="ltx_tag"):
        parent=tag_node.parent
        if parent and any("eqno" in cls for cls in parent.get("class",[])):
            tag_node.decompose()

    for junk in document.find_all(class_=JUNK_CLASSES):
        junk.decompose()

    for table_node in document.find_all(class_=["ltx_table","ltx_tabular"]):
        if not table_node.find(class_=re.compile("eqn_row")):
            table_node.decompose()

    process_prose_nodes(document)
    clean_math_output(document)

    elements=document.find_all(class_=TARGET_CLASSES)
    element_ids={id(el) for el in elements}
    text_blocks=[]

    def add(block):
        if block and (not text_blocks or block!=text_blocks[-1]):
            text_blocks.append(block)

    outer_elements=[el for el in elements if not any(id(parent) in element_ids for parent in el.parents)]

    for el in outer_elements:
        el_classes=set(el.get("class",[]))

        if "ltx_p" in el_classes and not (el_classes & DISPLAY_EQ_CLASSES):
            equations=el.find_all(class_=list(DISPLAY_EQ_CLASSES))
            equation_ids={id(eq) for eq in equations}
            outermost=[eq for eq in equations if not any(id(p) in equation_ids for p in eq.parents)]
            for eq in outermost:
                eq_text=eq.get_text().strip()
                eq.replace_with(f"\n\n[eq] {eq_text}\n\n" if eq_text else "\n\n")
            for sub_block in el.get_text().split("\n\n"):
                add(sub_block.strip())
            continue

        text=el.get_text(separator=" " if "ltx_proof" in el_classes else "").strip()
        if not text:
            continue
        if el_classes & DISPLAY_EQ_CLASSES:
            add(f"[eq] {text}")
        elif "ltx_proof" in el_classes:
            add("[proof] "+re.sub(r"^proof[\.\:\s]+","",text,flags=re.IGNORECASE))
        elif "ltx_title_section" in el_classes:
            add(f"[section] {text}")
        else:
            add(text)

    section_count=len(document.find_all(class_=HEADING_CLASSES))
    return clean_paper_text("\n\n".join(text_blocks)),len(text_blocks),section_count


def find_quarantine_reason(body:str,block_count:int,section_count:int):
    if any(marker in body for marker in ("lx@","lxSVG","\\pgf")):
        return "figure_or_latemxl_code"
    if len(body)<=1500 or section_count<2 or block_count<8:
        return f"partial_conversion(len={len(body)},sec={section_count},blk={block_count})"
    body_no_urls=re.sub(r"https?://\S+","",body)
    if (len(re.findall(r"\b[a-zA-Z]{25,}\b",body_no_urls))>=2
            or len(re.findall(r"\\(?:text|mbox|textit)\{([^\s}]{35,})\}",body))>=2):
        return "squished_text"
    return None


def write_atomic(path:Path,content:str):
    tmp_path=path.with_name(f"{path.name}.tmp")
    with open(tmp_path,"w",encoding="utf-8",newline="\n") as f:
        f.write(content)
    tmp_path.replace(path)


def download_txt_arxiv(download_dir:Path,query:str="cat:cs.LG AND 'neural networks'",max_results:int=30,skip_count:int=0)->int:
    download_dir.mkdir(parents=True,exist_ok=True)
    quarantine_dir=download_dir.parent/"arxiv_texts_quarantine"
    quarantine_dir.mkdir(parents=True,exist_ok=True)

    client=arxiv.Client(page_size=300)
    search_query=arxiv.Search(query=query,max_results=50000,sort_by=arxiv.SortCriterion.Relevance)

    download_count=0
    next_request_at=0.0
    results_stream=islice(client.results(search_query),skip_count,None)

    try:
        with requests.Session() as session:
            session.headers.update({"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) ResearchScript/1.0"})

            for offset_idx,paper in enumerate(results_stream,start=skip_count):
                if download_count>=max_results:
                    break

                raw_id=paper.entry_id.split("/abs/")[-1]
                clean_arxiv_id=re.sub(r"v\d+$","",raw_id)
                filename=f"{clean_arxiv_id.replace('/','_')}.txt"
                filepath=download_dir/filename
                q_filepath=quarantine_dir/filename

                if q_filepath.exists():
                    print(f"ALREADY QUARANTINED--{paper.title}")
                    continue
                if filepath.exists():
                    if filepath.stat().st_size>1:
                        print(f"FILE ALREADY EXISTS--{paper.title}")
                        continue
                    print(f"FOUND CORRUPT FILE. DELETING AND RETRYING--{paper.title}")
                    filepath.unlink()

                try:
                    time.sleep(max(0.0,next_request_at-time.monotonic()))
                    try:
                        response=_fetch_ar5iv_html(session,"https://ar5iv.labs.arxiv.org/html/"+clean_arxiv_id,clean_arxiv_id)
                    finally:
                        next_request_at=time.monotonic()+REQUEST_GAP_S

                    if response is None or response.status_code!=200:
                        status_info=response.status_code if response is not None else "NO_RESPONSE"
                        print(f"FAILED TO DOWNLOAD (STATUS CODE--{status_info})")
                        continue

                    body,block_count,section_count=extract_paper(response.text)
                    content=(
                        f"[title] {normalize_metadata(paper.title)}\n"
                        f"[abstract] {normalize_metadata(paper.summary)}\n"
                        f"[body] {body}\n\n"
                    )
                    reason=find_quarantine_reason(body,block_count,section_count)
                    if reason:
                        print(f"QUARANTINED ({reason})--{paper.title}")
                        write_atomic(q_filepath,f"[quarantine_reason] {reason}\n{content}")
                    else:
                        write_atomic(filepath,content)
                        print(f"SUCCESS--DOWNLOADED {paper.title}")
                        download_count+=1

                except Exception as e:
                    print(f"ERROR DOWNLOADING PAPER--{e}")
    except Exception as e:
        print(f"ERROR OCCURRED-- {e}")

    return download_count


def main():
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
    download_txt_arxiv(target_directory,query=query_string,max_results=num_papers)

if __name__=="__main__":
    main()