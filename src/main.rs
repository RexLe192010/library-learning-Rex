// In code, hyphens become underscores. So `lambda-gym` → `lambda_gym`.
use lambda_gym::{hello_from_library, add};

fn main() {
    // Call a function defined in the library
    hello_from_library();

    let x = 3;
    let y = 4;
    let sum = add(x, y);
    println!("3 + 4 = {}", sum);
}
