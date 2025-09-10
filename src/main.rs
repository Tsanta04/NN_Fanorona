mod network;
mod utils;

use network::Network;

fn main() {
    // Exemple de réseau
    let dims = vec![46usize, 128, 128, 64];
    let mut net = Network::new(dims, 12345);

    // Hyperparamètres
    let lr = 0.01;
    let epochs = 5;

    // Exemple d’un dataset factice
    let x_example = vec![0.0; 46]; // entrée factice
    let mut mask = vec![vec![0u8; 9]; 9];
    for i in 0..9 { for j in 0..9 { mask[i][j] = 1; } }
    let dataset = vec![(x_example, 2usize, 5usize, mask)];

    // Entraînement
    for epoch in 0..epochs {
        let mut total_loss = 0.0;
        for (x, d_star, a_star, m) in dataset.iter() {
            let (loss, d_w_all, db_all, d_w_d, db_d, d_w_a, db_a) =
                net.loss_and_gradients(x, *d_star, *a_star, m);
            total_loss += loss;
            net.apply_gradients(&d_w_all, &db_all, &d_w_d, &db_d, &d_w_a, &db_a, lr);
        }
        println!("Epoch {}: loss = {}", epoch + 1, total_loss);
    }
}
