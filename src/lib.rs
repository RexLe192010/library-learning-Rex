pub fn add(left: u64, right: u64) -> u64 {
    left + right
}

/// The library crate for “lambda-gym”.
/// Its crate identifier is `lambda_gym` (underscore).
pub fn hello_from_library() {
    println!("Hello from the `lambda_gym` library!");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_works() {
        let result = add(2, 2);
        assert_eq!(result, 4);
    }
}
