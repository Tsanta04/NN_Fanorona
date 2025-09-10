pub struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    pub fn new(seed: u64) -> Self { Self { state: seed } }

    /// retourne un u64 pseudo-aléatoire
    fn next_u64(&mut self) -> u64 {
        // constants for LCG (from Numerical Recipes style)
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.state
    }

    /// retourne un f64 dans (-0.5, 0.5)
    pub fn next_f64_centered(&mut self) -> f64 {
        let r = self.next_u64();
        // convertir sur [0,1)
        let u = (r as f64) / (u64::MAX as f64 + 1.0);
        u - 0.5
    }
}

/// Utilitaires linéaires et math
pub fn softmax_stable(x: &Vec<f64>) -> Vec<f64> {
    // calcule softmax de x (stabilité numérique)
    let max_x = x.iter().cloned().fold(std::f64::NEG_INFINITY, f64::max);
    let mut exps: Vec<f64> = x.iter().map(|v| (v - max_x).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if sum == 0.0 {
        // éviter division par 0: renvoyer distribution uniforme
        let n = exps.len();
        vec![1.0 / n as f64; n]
    } else {
        for e in &mut exps { *e /= sum; }
        exps
    }
}

/// produit matrice (m x n) * vecteur (n) -> vecteur (m)
pub fn mat_vec_mul(mat: &Vec<Vec<f64>>, vec: &Vec<f64>) -> Vec<f64> {
    let m = mat.len();
    if m == 0 { return vec![]; }
    let n = mat[0].len();
    assert_eq!(n, vec.len(), "mat_vec_mul: shape mismatch");
    let mut out = vec![0.0; m];
    for i in 0..m {
        let mut s = 0.0;
        for j in 0..n {
            s += mat[i][j] * vec[j];
        }
        out[i] = s;
    }
    out
}

/// outer product: a (m), b (n) -> matrix m x n
pub fn outer(a: &Vec<f64>, b: &Vec<f64>) -> Vec<Vec<f64>> {
    let m = a.len();
    let n = b.len();
    let mut mat = vec![vec![0.0; n]; m];
    for i in 0..m {
        for j in 0..n {
            mat[i][j] = a[i] * b[j];
        }
    }
    mat
}

/// subtract vector src scaled into target: target -= lr * src
pub fn vec_sub_scaled_inplace(target: &mut Vec<f64>, src: &Vec<f64>, lr: f64) {
    assert_eq!(target.len(), src.len());
    for i in 0..target.len() { target[i] -= lr * src[i]; }
}

/// subtract matrix src scaled into target: target -= lr*src
pub fn mat_sub_scaled_inplace(target: &mut Vec<Vec<f64>>, src: &Vec<Vec<f64>>, lr: f64) {
    let r = target.len();
    let c = if r>0 { target[0].len() } else { 0 };
    assert_eq!(r, src.len());
    for i in 0..r {
        assert_eq!(c, src[i].len());
        for j in 0..c {
            target[i][j] -= lr * src[i][j];
        }
    }
}