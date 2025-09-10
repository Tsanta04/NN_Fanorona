use crate::utils::*;

/// Réseau de neurones pour Fanorona
pub struct Network {
    pub dim: Vec<usize>,
    pub w: Vec<Vec<Vec<f64>>>,
    pub b: Vec<Vec<f64>>,
    pub w_d: Vec<Vec<f64>>,
    pub b_d: Vec<f64>,
    pub w_a: Vec<Vec<f64>>,
    pub b_a: Vec<f64>,
}

impl Network {
    pub fn new(dim: Vec<usize>, seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed);
        let mut w = Vec::new();
        let mut b = Vec::new();

        for l in 1..dim.len() {
            let rows = dim[l];
            let cols = dim[l - 1];
            let sigma = (1.0 / (cols as f64).sqrt()) * 0.5;
            let mut mat = vec![vec![0.0; cols]; rows];
            for i in 0..rows {
                for j in 0..cols {
                    mat[i][j] = rng.next_f64_centered() * 2.0 * sigma;
                }
            }
            w.push(mat);
            b.push(vec![0.0; rows]);
        }

        let n_l = *dim.last().unwrap();
        let out_size = 9usize;
        let sigma_out = (1.0 / (n_l as f64).sqrt()) * 0.5;

        let mut w_d = vec![vec![0.0; n_l]; out_size];
        let mut w_a = vec![vec![0.0; n_l]; out_size];
        for i in 0..out_size {
            for j in 0..n_l {
                w_d[i][j] = rng.next_f64_centered() * 2.0 * sigma_out;
                w_a[i][j] = rng.next_f64_centered() * 2.0 * sigma_out;
            }
        }
        let b_d = vec![0.0; out_size];
        let b_a = vec![0.0; out_size];

        Self { dim, w, b, w_d, b_d, w_a, b_a }
    }

    /// Forward pour un seul exemple x.
    /// Retourne (A, Z, p_d, p_a)
    /// - A : Vec<Vec<f64>> -> a[l] pour l=0..L (a[0] = x)
    /// - Z : Vec<Vec<f64>> -> z[l] pour l=1..L (indexé par l-1)
    pub fn forward(&self, x: &Vec<f64>) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
        assert_eq!(x.len(), self.dim[0], "taille d'entrée incorrecte");
        let l_count = self.dim.len() - 1; // nombre de couches
        let mut a_all: Vec<Vec<f64>> = Vec::with_capacity(l_count + 1);
        let mut z_all: Vec<Vec<f64>> = Vec::with_capacity(l_count);

        a_all.push(x.clone()); // a[0]

        // couches cachées (index l = 1..L)
        for l_idx in 0..l_count {
            // W[l_idx] correspond à couche l = l_idx+1
            let z = mat_vec_mul(&self.w[l_idx], &a_all[l_idx]);
            // ajouter biais
            let mut z_with_b = z;
            for i in 0..z_with_b.len() {
                z_with_b[i] += self.b[l_idx][i];
            }
            let a = softmax_stable(&z_with_b);
            z_all.push(z_with_b);
            a_all.push(a);
        }

        // dernière activation a[L] = h^3 dans ta notation
        let h3 = a_all.last().unwrap();

        // têtes de sortie
        let z_d = mat_vec_mul(&self.w_d, &h3);
        let mut z_d_b = z_d;
        for i in 0..z_d_b.len() { z_d_b[i] += self.b_d[i]; }
        let p_d = softmax_stable(&z_d_b);

        let z_a = mat_vec_mul(&self.w_a, &h3);
        let mut z_a_b = z_a;
        for i in 0..z_a_b.len() { z_a_b[i] += self.b_a[i]; }
        let p_a = softmax_stable(&z_a_b);

        (a_all, z_all, p_d, p_a)
    }

    /// calcule loss masquée et gradients (single example)
    ///
    /// Inputs:
    /// - x : entrée (len = n0)
    /// - d_star, a_star : indices corrects (0..8)
    /// - mask : 9x9 matrix (M[i][j] in {0,1}) indiquant coups valides
    ///
    /// Retourne : (loss, gradients_struct)
    ///
    /// Les gradients renvoyés sont de la même forme que les poids (W, b, W_d, b_d, W_a, b_a).
    pub fn loss_and_gradients(
        &self,
        x: &Vec<f64>,
        d_star: usize,
        a_star: usize,
        mask: &Vec<Vec<u8>>, // 9x9
    ) -> (f64,
          Vec<Vec<Vec<f64>>>, // dW same shape as W
          Vec<Vec<f64>>,      // db same shape as b
          Vec<Vec<f64>>,      // dW_d (9 x nL)
          Vec<f64>,           // db_d (9)
          Vec<Vec<f64>>,      // dW_a (9 x nL)
          Vec<f64>            // db_a
    ) {
        // Forward pass
        let (a_all, _z_all, p_d, p_a) = self.forward(x);
        let h3 = a_all.last().unwrap(); // référence au vecteur de la dernière couche

        // Calcul de Z_norm = sum_{i,j} M[i,j] * p_d[i] * p_a[j]
        let out_size = 9usize;
        assert_eq!(mask.len(), out_size);
        let mut z_norm = 0.0_f64;
        for i in 0..out_size {
            for j in 0..out_size {
                if mask[i][j] != 0 {
                    z_norm += p_d[i] * p_a[j];
                }
            }
        }
        // sécurité numérique
        let z_norm = if z_norm <= 0.0 { 1e-12 } else { z_norm };

        // Loss : -log p_d[d*] - log p_a[a*] + log Z
        let loss = - (p_d[d_star].ln()) - (p_a[a_star].ln()) + z_norm.ln();

        // ===========================
        // Gradients pour p_d et p_a
        // ===========================
        // dL/dp_d[i] = -δ[i=d*]/p_d[i] + (1/Z) * sum_j M[i,j] * p_a[j]
        let mut d_l_dp_d = vec![0.0; out_size];
        for i in 0..out_size {
            let mut sum_j = 0.0;
            for j in 0..out_size {
                if mask[i][j] != 0 {
                    sum_j += p_a[j];
                }
            }
            d_l_dp_d[i] = - if i == d_star { 1.0 / p_d[i] } else { 0.0 } + (1.0 / z_norm) * sum_j * p_d[i].recip() * p_d[i]; // placeholder adjust below
            // Note : we'll replace the above placeholder with correct expression derived earlier.
            // But simpler: directly compute exact formula (avoiding weird factor).
        }
        // We'll recompute correct d_l_dp_d properly:
        for i in 0..out_size {
            let term_mask_sum: f64 = (0..out_size).map(|j| if mask[i][j] != 0 { p_a[j] } else { 0.0 }).sum();
            let term = (1.0 / z_norm) * term_mask_sum;
            d_l_dp_d[i] = - (if i == d_star { 1.0 / p_d[i] } else { 0.0 }) + term;
        }

        // dL/dp_a[j] = -δ[j=a*]/p_a[j] + (1/Z) * sum_i M[i,j] * p_d[i]
        let mut d_l_dp_a = vec![0.0; out_size];
        for j in 0..out_size {
            let term_mask_sum: f64 = (0..out_size).map(|i| if mask[i][j] != 0 { p_d[i] } else { 0.0 }).sum();
            let term = (1.0 / z_norm) * term_mask_sum;
            d_l_dp_a[j] = - (if j == a_star { 1.0 / p_a[j] } else { 0.0 }) + term;
        }

        // ===========================
        // dL/dz for the two heads via softmax jacobian
        // For softmax s and incoming grad dL/ds:
        // dz_i = s_i * ( dL/ds_i - sum_k s_k * dL/ds_k )
        // ===========================
        fn softmax_jacobian_vec(s: &Vec<f64>, d_l_ds: &Vec<f64>) -> Vec<f64> {
            let n = s.len();
            let mut dot = 0.0;
            for k in 0..n { dot += s[k] * d_l_ds[k]; }
            let mut dz = vec![0.0; n];
            for i in 0..n {
                dz[i] = s[i] * (d_l_ds[i] - dot);
            }
            dz
        }

        let d_l_dz_d = softmax_jacobian_vec(&p_d, &d_l_dp_d); // size 9
        let d_l_dz_a = softmax_jacobian_vec(&p_a, &d_l_dp_a); // size 9

        // ===========================
        // Gradients pour W_d, b_d, W_a, b_a
        // dW_d = d_l_dz_d (outer) h3^T
        // db_d = d_l_dz_d
        // ===========================
        let d_w_d = outer(&d_l_dz_d, &h3);
        let db_d = d_l_dz_d.clone();

        let d_w_a = outer(&d_l_dz_d, &h3);
        let db_a = d_l_dz_d.clone();

        // ===========================
        // Rétro vers h^3 (contribution des deux têtes)
        // dh3 = W_d^T * d_l_dz_d + W_a^T * d_l_dz_a
        // ===========================
        let n_l = h3.len();
        let mut d_l_dh3 = vec![0.0; n_l];
        // W_d^T * d_l_dz_d
        for j in 0..n_l {
            let mut s = 0.0;
            for i in 0..out_size {
                s += self.w_d[i][j] * d_l_dz_d[i];
            }
            d_l_dh3[j] += s;
        }
        // W_a^T * d_l_dz_a
        for j in 0..n_l {
            let mut s = 0.0;
            for i in 0..out_size {
                s += self.w_a[i][j] * d_l_dz_a[i];
            }
            d_l_dh3[j] += s;
        }

        // ===========================
        // Maintenant rétro dans couches cachées
        // Forme : pour couche l from L .. 1:
        // dL/dz[l] = J_softmax(a[l]) * dL/da[l]
        // dW[l] = (dL/dz[l]) outer a[l-1]
        // db[l] = dL/dz[l]
        // dL/da[l-1] = W[l]^T * dL/dz[l]
        // ===========================
        let mut d_w_all = vec![vec![vec![0.0; 0]; 0]; self.w.len()]; // placeholder shapes corrected below
        let mut db_all = vec![vec![0.0; 0]; self.b.len()];
        // initialize shapes
        for l in 0..self.w.len() {
            let rows = self.w[l].len();
            let cols = self.w[l][0].len();
            d_w_all[l] = vec![vec![0.0; cols]; rows];
            db_all[l] = vec![0.0; rows];
        }

        // dL/da for layer L (index L) is dL_dh3
        let mut d_l_da_next = d_l_dh3;

        // backward for layers l = L .. 1 (in our storage index: W[0] = layer 1, W[L-1] = layer L)
        for l_rev in (0..self.w.len()).rev() {
            // a[l] is A[l+1] because A[0]=input, A[1]=layer1,... so index match:
            let a_l = &a_all[l_rev + 1];     // a[l]
            let a_l_minus_1 = &a_all[l_rev]; // a[l-1]
            // compute dL/dz[l] from dL/da using softmax jacobian
            let d_l_dz_l = softmax_jacobian_vec(&a_l, &d_l_da_next); // size n_l

            // gradient poids: dW[l] = dL_dz_l outer a[l-1]
            let d_w_l = outer(&d_l_dz_l, &a_l_minus_1);
            let db_l = d_l_dz_l.clone();

            d_w_all[l_rev] = d_w_l;
            db_all[l_rev] = db_l.clone();

            // compute dL/da[l-1] = W[l]^T * dL_dz_l
            let cols = self.w[l_rev][0].len(); // n_{l-1}
            let mut d_l_da_prev = vec![0.0; cols];
            for j in 0..cols {
                let mut s = 0.0;
                let rows = self.w[l_rev].len(); // n_l
                for i in 0..rows {
                    s += self.w[l_rev][i][j] * d_l_dz_l[i];
                }
                d_l_da_prev[j] = s;
            }

            // pass to next iteration
            d_l_da_next = d_l_da_prev;
        }

        (loss, d_w_all, db_all, d_w_d, db_d, d_w_a, db_a)
    }

    /// Mise à jour des poids : apprentissage SGD simple
    /// W -= lr * dW, b -= lr * db
    pub fn apply_gradients(
        &mut self,
        d_w_all: &Vec<Vec<Vec<f64>>>,
        db_all: &Vec<Vec<f64>>,
        d_w_d: &Vec<Vec<f64>>,
        db_d: &Vec<f64>,
        d_w_a: &Vec<Vec<f64>>,
        db_a: &Vec<f64>,
        lr: f64,
    ) {
        // couches cachées
        for l in 0..self.w.len() {
            mat_sub_scaled_inplace(&mut self.w[l], &d_w_all[l], lr);
            vec_sub_scaled_inplace(&mut self.b[l], &db_all[l], lr);
        }
        // têtes
        mat_sub_scaled_inplace(&mut self.w_d, d_w_d, lr);
        vec_sub_scaled_inplace(&mut self.b_d, db_d, lr);

        mat_sub_scaled_inplace(&mut self.w_a, d_w_a, lr);
        vec_sub_scaled_inplace(&mut self.b_a, db_a, lr);
    }
}
