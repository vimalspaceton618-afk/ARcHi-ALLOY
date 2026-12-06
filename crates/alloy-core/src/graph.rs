//! Tiny reverse-mode scalar autograd for an independent CPU correctness oracle.
//! Not intended for production GPU training. Every operation has an explicit VJP.
#[derive(Clone, Copy, Debug)]
enum Op {
    Leaf,
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Exp(usize),
    Ln(usize),
    Sigmoid(usize),
    Rsqrt(usize),
}

#[derive(Clone, Copy, Debug)]
struct Node {
    value: f64,
    grad: f64,
    op: Op,
}

#[derive(Default)]
pub struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    pub fn new() -> Self {
        Self::default()
    }

    fn push(&mut self, value: f64, op: Op) -> usize {
        let id = self.nodes.len();
        self.nodes.push(Node {
            value,
            grad: 0.0,
            op,
        });
        id
    }

    pub fn leaf(&mut self, value: f64) -> usize {
        self.push(value, Op::Leaf)
    }
    pub fn value(&self, id: usize) -> f64 {
        self.nodes[id].value
    }
    pub fn grad(&self, id: usize) -> f64 {
        self.nodes[id].grad
    }
    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn add(&mut self, a: usize, b: usize) -> usize {
        self.push(self.value(a) + self.value(b), Op::Add(a, b))
    }
    pub fn sub(&mut self, a: usize, b: usize) -> usize {
        self.push(self.value(a) - self.value(b), Op::Sub(a, b))
    }
    pub fn mul(&mut self, a: usize, b: usize) -> usize {
        self.push(self.value(a) * self.value(b), Op::Mul(a, b))
    }
    pub fn div(&mut self, a: usize, b: usize) -> usize {
        self.push(self.value(a) / self.value(b), Op::Div(a, b))
    }
    pub fn exp(&mut self, a: usize) -> usize {
        self.push(self.value(a).exp(), Op::Exp(a))
    }
    pub fn ln(&mut self, a: usize) -> usize {
        self.push(self.value(a).ln(), Op::Ln(a))
    }
    pub fn sigmoid(&mut self, a: usize) -> usize {
        let x = self.value(a);
        let v = if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let y = x.exp();
            y / (1.0 + y)
        };
        self.push(v, Op::Sigmoid(a))
    }
    pub fn rsqrt(&mut self, a: usize) -> usize {
        self.push(1.0 / self.value(a).sqrt(), Op::Rsqrt(a))
    }
    pub fn scale(&mut self, a: usize, coefficient: f64) -> usize {
        let c = self.leaf(coefficient);
        self.mul(a, c)
    }

    pub fn backward(&mut self, root: usize) {
        for node in &mut self.nodes {
            node.grad = 0.0;
        }
        self.nodes[root].grad = 1.0;
        for id in (0..=root).rev() {
            let node = self.nodes[id];
            let g = node.grad;
            if g == 0.0 {
                continue;
            }
            match node.op {
                Op::Leaf => (),
                Op::Add(a, b) => {
                    self.nodes[a].grad += g;
                    self.nodes[b].grad += g;
                }
                Op::Sub(a, b) => {
                    self.nodes[a].grad += g;
                    self.nodes[b].grad -= g;
                }
                Op::Mul(a, b) => {
                    self.nodes[a].grad += g * self.nodes[b].value;
                    self.nodes[b].grad += g * self.nodes[a].value;
                }
                Op::Div(a, b) => {
                    self.nodes[a].grad += g / self.nodes[b].value;
                    self.nodes[b].grad -= g * self.nodes[a].value / self.nodes[b].value.powi(2);
                }
                Op::Exp(a) => self.nodes[a].grad += g * node.value,
                Op::Ln(a) => self.nodes[a].grad += g / self.nodes[a].value,
                Op::Sigmoid(a) => self.nodes[a].grad += g * node.value * (1.0 - node.value),
                Op::Rsqrt(a) => self.nodes[a].grad -= 0.5 * g * node.value.powi(3),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_reverse_mode() {
        let mut tape = Tape::new();
        let x = tape.leaf(2.0);
        let square = tape.mul(x, x);
        let scaled = tape.scale(x, 3.0);
        let f = tape.add(square, scaled);
        tape.backward(f);
        assert!((tape.value(f) - 10.0).abs() < 1e-12);
        assert!((tape.grad(x) - 7.0).abs() < 1e-12);
    }
    #[test]
    fn test_sigmoid_and_rsqrt_grad() {
        let mut tape = Tape::new();
        let x = tape.leaf(4.0);
        let y = tape.rsqrt(x);
        tape.backward(y);
        assert!((tape.grad(x) + 0.0625).abs() < 1e-12);
        let mut tape = Tape::new();
        let x = tape.leaf(0.0);
        let y = tape.sigmoid(x);
        tape.backward(y);
        assert!((tape.grad(x) - 0.25).abs() < 1e-12);
    }
}
