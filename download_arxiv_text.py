import arxiv
from pathlib import Path
import re
import requests
from bs4 import BeautifulSoup,Comment,NavigableString,ProcessingInstruction
import time
import unicodedata
from math_cleaner import clean_math_whitespaces,strip_font_commands

LIGATURE_AND_UNICODE_DICTIONARY={
    "\ufb00":"ff",
    "\ufb01":"fi",
    "\ufb02":"fl",
    "\ufb03":"ffi",
    "\ufb04":"ffl",
    "\ufb05":"st",
    "\ufb06":"st",
    "\u0132":"IJ",
    "\u0133":"ij",
    "\u0152":"OE",
    "\u0153":"oe",
    "\u00e6":"ae",
    "\u00c6":"AE",
    "\u2212":"-",
    "\u2010":"-",
    "\u2011":"-",
    "\u2012":"-",
    "\u2013":"-",
    "\u2014":"-",
    "\u2215":"/",
    "\u201c":"\"",
    "\u201d":"\"",
    "\u2018":"'",
    "\u2019":"'",
    "\u2026":"...",
    "\u2217":"",
    "\u2020":"",
    "\u2021":"",
    "\xa0":" ",
    "\u2000":" ",
    "\u2001":" ",
    "\u2002":" ",
    "\u2003":" ",
    "\u2004":" ",
    "\u2005":" ",
    "\u2006":" ",
    "\u2007":" ",
    "\u2008":" ",
    "\u2009":" ",
    "\u200a":" ",
    "\u202f":" ",
    "\u200b":"",
    "\u00ad":"",
}


def clean_paper_text(text:str)->str:
    text=text.replace("\r","").replace("\u200b","").replace("\u200c","").replace("\u200d","").replace("\u00ad","")
    paragraphs=[]
    for block in text.split("\n\n"):
        block=re.sub(r"\s+"," ",block).strip()
        if not block:
            continue
        block=re.sub(r'\s*\[cite\]\s*',' [cite] ',block)
        block=re.sub(r'([\(\[\{])\s+',r'\1',block)
        block=re.sub(r'\s+([\)\]\}])',r'\1',block)
        block=re.sub(r'\s+([,\.\?!;:])',r'\1',block)
        block=re.sub(r'(?<![\w"\'])\"\s+([^"\n]+?)\s+\"(?![\w"\'])',r'"\1"',block)
        block=re.sub(r'([a-zA-Z])-\s+([a-zA-Z])',r'\1-\2',block)
        block=re.sub(r' {2,}',' ',block).strip()
        paragraphs.append(block)
    return "\n\n".join(paragraphs).strip()

def clean_math_output(soup):
    for gfx in soup.find_all(["svg","picture"]):
        gfx.decompose()
    for gfx in soup.find_all(class_=re.compile(r"ltx_picture|ltx_svg|tikz|pgf",re.IGNORECASE)):
        gfx.decompose()
    for hidden_span in soup.find_all(class_=re.compile("ltx_visually_hidden|ltx_role_presentation",re.IGNORECASE)):
        hidden_span.decompose()

    math_tags=list(soup.find_all(["math","span","div"],class_=re.compile(r"ltx_math|ltx_Math",re.IGNORECASE)))
    math_tags.sort(key=lambda x:len(list(x.parents)),reverse=True)
    replaced_nodes=[]

    for math_tag in math_tags:
        if not math_tag.parent:
            continue
        if any(prev in math_tag.descendants for prev in replaced_nodes):
            continue

        latex_annotation=math_tag.find("annotation",{"encoding":"application/x-tex"})
        if latex_annotation:
            raw_latex=latex_annotation.get_text(strip=True)
            if not any(c in raw_latex for c in r"\^_=") and len(re.findall(r"[a-zA-Z]{3,}",raw_latex))>=4 and len(raw_latex)>35:
                clean_prose=re.sub(r"\s+"," ",raw_latex).strip()
                math_tag.replace_with(f" {clean_prose} ")
                replaced_nodes.append(math_tag)
                continue
            raw_latex=strip_font_commands(raw_latex)
            raw_latex=re.sub(r'\\(it|bf|rm|sf|tt)\s+([a-zA-Z0-9_+\-=<>!*()]+)',r'\2',raw_latex)
            raw_latex=clean_math_whitespaces(raw_latex)
            math_tag.replace_with(f"${raw_latex}$")
            replaced_nodes.append(math_tag)
        else:
            fallback_text=re.sub(r"\s+"," ",math_tag.get_text(separator=" ",strip=True)).strip()

            if not fallback_text or "lx@" in fallback_text or "lxSVG" in fallback_text:
                math_tag.decompose()

            elif fallback_text.startswith("$") and fallback_text.endswith("$"):
                math_tag.replace_with(fallback_text)
                replaced_nodes.append(math_tag)

            elif not any(c in fallback_text for c in r"\^_=") and len(re.findall(r"[a-zA-Z]{3,}",fallback_text))>=4:
                math_tag.replace_with(fallback_text)
                replaced_nodes.append(math_tag)
            else:
                math_tag.replace_with(f"${fallback_text}$")
                replaced_nodes.append(math_tag)
    return soup


def normalize_metadata(text:str)->str:
    text=unicodedata.normalize("NFKC",text)
    text=re.sub(r"\s+"," ",text).strip()
    parts=re.split(r"(\$\$.*?\$\$|(?<!\\)\$(?!\$|\s)(?!\d+(?:[.,]\d+)*\s*\$).*?(?<!\\|\s)\$)",text,flags=re.DOTALL)
    
    for i in range(0,len(parts),2):
        seg=re.sub(r"\{\\(?:bf|it|rm|sf|tt)\s+([^{}]+)\}",r"\1",parts[i])
        seg=re.sub(r"\\(?:emph|textbf|textit|textrm|underline)\{([^{}]+)\}",r"\1",seg)
        parts[i]=seg.replace("``",'"').replace("''",'"')
    return "".join(parts)


def _is_non_prose_node(node)->bool:
    if type(node) is not NavigableString:
        return True
    if isinstance(node,(Comment,ProcessingInstruction)):
        return True
    for parent in node.parents:
        if parent.name in ["math","annotation","script","style"]:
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
            cleaned_text=unicodedata.normalize("NFKC",orignal_text)
            for unicode_char,replacements in LIGATURE_AND_UNICODE_DICTIONARY.items():
                cleaned_text=cleaned_text.replace(unicode_char,replacements)
            node.replace_with(cleaned_text)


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


def download_txt_arxiv(download_dir:Path,query:str="cat:cs.LG AND 'neural networks'",max_results:int=30)->int:
    download_dir.mkdir(parents=True,exist_ok=True)
    quarantine_dir=download_dir.parent/"arxiv_texts_quarantine"
    quarantine_dir.mkdir(parents=True,exist_ok=True)

    client=arxiv.Client(page_size=500)
    search_query=arxiv.Search(
        query=query,
        max_results=50000,
        sort_by=arxiv.SortCriterion.Relevance
    )

    download_count=0
    display_eq_classes={"ltx_eqn_block","ltx_equation","ltx_equationgroup","ltx_eqn_row","ltx_displaymath"}
    try:
        with requests.Session() as session:
            session.headers.update({"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) ResearchScript/1.0"})

            for paper in client.results(search_query):
                if download_count>=max_results:
                    break

                raw_id=paper.entry_id.split("/abs/")[-1]
                clean_arxiv_id=re.sub(r"v\d+$","",raw_id)
                safe_id=clean_arxiv_id.replace("/","_")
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
                    response=_fetch_ar5iv_html(session,ar5iv_url,clean_arxiv_id)

                    if response is not None and response.status_code==200:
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
                                    "ltx_author","ltx_authors","ltx_role_affiliation","ltx_email",
                                    "ltx_orcid","ltx_abstract","ltx_classification","ltx_bibliography",
                                    "ltx_acknowledgement","ltx_acknowledgments",
                                    "ltx_running_head","ltx_pagination","ltx_page_number",
                                    "ltx_history","ltx_copyright","ltx_note","ltx_notes","ltx_footnote",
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
                                el_classes=set(el.get("class",[]))
                                if "ltx_p" in el_classes and not (el_classes & display_eq_classes):
                                    nested_eqs=[
                                        eq for eq in el.find_all(class_=list(display_eq_classes))
                                        if not any(p in el.find_all(class_=list(display_eq_classes)) for p in eq.parents)
                                    ]
                                    for nested_eq in nested_eqs:
                                        eq_text=nested_eq.get_text(separator="").strip()
                                        nested_eq.replace_with(f"\n\n[eq] {eq_text}\n\n" if eq_text else "\n\n")
                                    for sub_block in el.get_text(separator="").split("\n\n"):
                                        sub_text=sub_block.strip()
                                        if sub_text and sub_text!=last_text:
                                            text_blocks.append(sub_text)
                                            last_text=sub_text
                                    continue

                                sep=" " if "ltx_proof" in el_classes else ""
                                text=el.get_text(separator=sep).strip()
                                if not text:
                                    continue

                                if el_classes & display_eq_classes:
                                    formatted_block=f"[eq] {text}"
                                elif "ltx_proof" in el_classes:
                                    cleaned_proof=re.sub(r"^proof[\.\:\s]+","",text,flags=re.IGNORECASE)
                                    formatted_block=f"[proof] {cleaned_proof}"
                                elif "ltx_title_section" in el_classes:
                                    formatted_block=f"[section] {text}"
                                else:
                                    formatted_block=text

                                if formatted_block!=last_text:
                                    text_blocks.append(formatted_block)
                                    last_text=formatted_block

                            full_paper="\n\n".join(text_blocks)
                            section_count=len(document_container.find_all(class_=["ltx_title_section","ltx_title_subsection","ltx_title_subsubsection"]))
                        else:
                            full_paper=""
                            text_blocks=[]
                            section_count=0

                        full_paper=clean_paper_text(full_paper)

                        body_no_urls=re.sub(r"https?://\S+","",full_paper)
                        quarantine_reason=None

                        if any(m in full_paper for m in ("lx@","lxSVG","\\pgf")):
                            quarantine_reason="figure_or_latemxl_code"
                        elif len(full_paper.strip())<=1500 or section_count<2 or len(text_blocks)<8:
                            quarantine_reason=f"partial_conversion(len={len(full_paper)},sec={section_count},blk={len(text_blocks)})"
                        elif len(re.findall(r"\b[a-zA-Z]{25,}\b",body_no_urls))>=2 or len(re.findall(r"\\(?:text|mbox|textit)\{([^\s}]{35,})\}",full_paper))>=2:
                            quarantine_reason="squished_text"


                        if quarantine_reason:
                            print(f"QUARANTINED ({quarantine_reason})--{paper.title}")
                            with open(q_filepath,"w",encoding="utf-8",newline="\n") as qf:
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
                            f"[body] {full_paper}\n\n"
                        )

                        tmp_path=filepath.parent/f"{filepath.name}.tmp"
                        with open(tmp_path,"w",encoding="utf-8",newline="\n") as f:
                            f.write(file_content)
                        tmp_path.replace(filepath)

                        if filepath.stat().st_size>1:
                            print(f"SUCCESS--DOWNLOADED {paper.title}")
                            download_count+=1
                        else:
                            filepath.unlink()
                    else:
                        status_info=response.status_code if response is not None else "NO_RESPONSE"
                        print(f"FAILED TO DOWNLOAD (STATUS CODE--{status_info})")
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