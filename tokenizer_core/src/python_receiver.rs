use std::io;

pub fn read_python_file()->Vec<String>{
    let mut buf=String::new();
    io::stdin()
        .read_line(&mut buf)
        .expect("Failed to read line.");
    
    serde_json::from_str(buf.trim())
        .expect("Failed to parse JSON List.")
}
