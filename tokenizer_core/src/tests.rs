use super::*;

fn setup_tokenizer()->(Tokenizer,usize){

    if !Path::new("merges.bin").exists(){
        bpe(&create_dataset().0);
    }
    let merges=loader("merges.bin");
    let max_vocab_id=256+SPECIAL_TOKENS.len()+merges.len();

    (Tokenizer::new(&merges),max_vocab_id)
}

fn assert_valid_roundtrip(tokenizer:&Tokenizer,text:&str,max_vocab_id:usize,label:&str)->Vec<u16>{

    let ids=tokenizer.encode(text);
    assert!(ids.iter().all(|&id|(id as usize)<max_vocab_id),"OOV ID IN {label}");
    assert_eq!(text,tokenizer.decode(&ids).unwrap(),"ROUND-TRIP MISMATCH IN {label}");

    for &tag in SPECIAL_TOKENS{
        let tag_id=get_special_id(tag).unwrap();
        let actual=ids.iter().filter(|&&id|id==tag_id).count();

        assert_eq!(actual,text.matches(tag).count(),"TAG {tag} MISMATCH IN {label}");
    }
    ids
}

fn build_dynamic_cases()->Vec<String>{
    let packed=SPECIAL_TOKENS.concat();
    let spaced=SPECIAL_TOKENS.join(" ");

    let interleaved=SPECIAL_TOKENS
        .iter()
        .enumerate()
        .map(|(i,t)|format!("{t} segment_{i}"))
        .collect::<Vec<_>>()
        .join("\n");

    let broken_tags=SPECIAL_TOKENS
        .iter()
        .map(|t|{
            let trimmed=&t[1..t.len().saturating_sub(1)];
            format!("{} {} my_{}_var",&t[1..],&t[..t.len().saturating_sub(1)],trimmed)
        })
        .collect::<Vec<_>>()
        .join(" ");

    let first=SPECIAL_TOKENS.first().copied().unwrap_or("");
    let last=SPECIAL_TOKENS.last().copied().unwrap_or("");
    let math_wrapped=format!("{first} $\\mathbf{{W_{{1}}}} + \\beta{{x}} = \\sum i$ {last}");

    vec![
        packed,
        spaced,
        interleaved,
        broken_tags,
        math_wrapped,
        "∇_θ L(θ) ≈ ∑_{i=1}^n ∂ℓ_i/∂θ  ‖x‖₂ ≤ 1  ﬁ ﬂ".into(),
        String::new(),
        "   \n\t  ".into(),
    ]
}

// This is the most imp part of the test it creates a list of edge cases directly from SPECIAL_TOKENS list.
// It still has math and latex because irrespective of wht the tokenizer is tokenizing it should be able to decode any text,and latex math offers that complexity for a good edge case.

#[test]
fn test_tokenizer_effectiveness_and_tags(){
    let (tokenizer,max_vocab_id)=setup_tokenizer();

    let sample=SPECIAL_TOKENS
        .iter()
        .enumerate()
        .map(|(i,t)|format!("{t} payload {i}"))
        .collect::<Vec<_>>()
        .join(" ");

    let ids=assert_valid_roundtrip(&tokenizer,&sample,max_vocab_id,"sample");
    for &tag in SPECIAL_TOKENS{
        assert!(ids.contains(&get_special_id(tag).unwrap()),"MISSING {tag} IN SAMPLE");
    }

    for case in build_dynamic_cases(){
        let case_ids=assert_valid_roundtrip(&tokenizer,&case,max_vocab_id,&case);
        println!(
            "PASS | toks={:2} | bytes={:3} | B/T={:.2} | {:?}",
            case_ids.len(),
            case.len(),
            case.len() as f64/case_ids.len().max(1) as f64,
            case
        );
    }

    if let Ok(entries)=fs::read_dir("../dataset/arxiv_texts"){
        let (mut bytes,mut tokens,mut count)=(0,0,0);

        for path in entries.flatten().map(|e|e.path()).filter(|p|p.extension().is_some_and(|e|e=="txt")).take(100){
            if let Ok(text)=fs::read_to_string(&path){
                tokens+=assert_valid_roundtrip(&tokenizer,&text,max_vocab_id,&path.display().to_string()).len();
                bytes+=text.len();
                count+=1;
            }
        }
        if tokens>0{
            println!("\nFIRST {count} PAPERS: {bytes} bytes -> {tokens} tokens ({:.2} B/T)",bytes as f64/tokens as f64);
        }
    }
}

// This function runs assert_valid_roundtrip across three sets one containing every special token, all edge cases from build_dynamic_cases() and up to 100 real papers.
// I need to make this more modular as rn it only accepts txt files from arxiv_texts.


#[test]
fn test_train_and_val_bins(){
    assert!(
        Path::new("merges.bin").exists() && Path::new("train.bin").exists() && Path::new("val.bin").exists(),
        "MISSING BINARY FILES. RUN `cargo run` FIRST."
    );

    let (tokenizer,max_vocab_id)=setup_tokenizer();
    let load_bin=|path:&str|->Vec<u16>{
        let raw=fs::read(path).unwrap_or_else(|_|panic!("FAILED TO READ {path}"));
        assert_eq!(raw.len()%2,0,"{path} BYTE LENGTH ({}) IS ODD",raw.len());

        let ids:Vec<u16>=raw.as_chunks::<2>().0.iter().map(|&c|u16::from_le_bytes(c)).collect();

        assert!(ids.iter().all(|&id|(id as usize)<max_vocab_id),"{path} HAS OOV TOKEN ID");
        println!("{path:<9} | {} tokens | {} bytes",ids.len(),raw.len());
        ids
    };

    let train_ids=load_bin("train.bin");
    let val_ids=load_bin("val.bin");

    assert!(train_ids.len()>=200);
    assert_eq!(train_ids[0],get_special_id("[title]").unwrap());

    let head=tokenizer.decode(&train_ids[..200]).unwrap();
    assert!(head.starts_with("[title]"));
    println!("\n--- TRAIN.BIN HEAD ---\n{head}\n");

    assert!(val_ids.len()>=10);

    let tail=&val_ids[val_ids.len()-10..];
    assert!(tail.contains(&get_special_id("<|endoftext|>").unwrap()));

    let tail_text=tokenizer.decode(tail).unwrap();
    assert!(tail_text.ends_with("<|endoftext|>\n\n"));
    println!("VAL.BIN TAIL: {tail:?} -> {tail_text:?}");
}

#[test]
fn verify_incremental_bpe(){

    let toy=SPECIAL_TOKENS
        .iter()
        .map(|t|format!("{t} aaaa bbbb aaaa gradient descent"))
        .collect::<Vec<_>>()
        .join("\n");

    let mut counts:HashMap<Vec<u16>,usize>=HashMap::new();
    for chunk in split_text(&toy){
        let toks=get_special_id(chunk).map_or_else(||chunk.bytes().map(u16::from).collect(),|id|vec![id]);
        *counts.entry(toks).or_insert(0)+=1;
    }

    let mut inc:Vec<(Vec<u16>,usize)>=counts.into_iter().collect();

    let mut naive=inc.clone();
    let mut pairs=count_pairs(&inc);
    let mut next_id=256+SPECIAL_TOKENS.len() as u16;

    let best_of=|map:&IndexMap<(u16,u16),usize>|{
        map.iter().max_by(|a,b|a.1.cmp(b.1).then_with(||b.0.cmp(a.0))).map(|(&p,&f)|(p,f))
    };

    for step in 0..40{
        let best=best_of(&pairs);
        assert_eq!(best,best_of(&count_pairs(&naive)),"MISMATCH AT STEP {step}");
        let Some((pair,_))=best else{break};

        pairs.swap_remove(&pair);
        for (chunk,freq) in &mut inc{

            if !chunk.windows(2).any(|w|(w[0],w[1])==pair){continue;}

            for w in chunk.windows(2).filter(|w|(w[0],w[1])!=pair){
                adjust_pairs(&mut pairs,(w[0],w[1]),-(*freq as isize));
            }

            *chunk=apply_merge(chunk,pair,next_id);

            for w in chunk.windows(2){
                adjust_pairs(&mut pairs,(w[0],w[1]),*freq as isize);
            }
        }

        for (chunk,_) in &mut naive{
            *chunk=apply_merge(chunk,pair,next_id);
        }
        next_id+=1;
    }
    println!("PASS | INCREMENTAL PAIR UPDATES MATCH FULL RECOUNT ACROSS 40 MERGES.");
}

// I wrote an naive tokenizer to check if my logic inside main`s bpe holds cleanly as despite the approach the merges should be same comparing the twos outputs should hence yield the same results.
