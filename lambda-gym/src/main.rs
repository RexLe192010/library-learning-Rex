use lambda_gym::{hello_from_library, add, main_test};

fn main() {
    hello_from_library();

    let x = 3;
    let y = 4;
    let sum = add(x, y);
    println!("3 + 4 = {}", sum);

    main_test();
}
