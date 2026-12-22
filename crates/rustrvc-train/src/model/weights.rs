//! PyTorch names for the networks' parameters, and moving values between a module and a
//! name → tensor map (a `state_dict`).
//!
//! Field names are PyTorch's, so paths match except where PyTorch's module lists hold
//! parameter-free modules: the flow's couplings are `flow.flows.{0,2,4,6}` (a `Flip`
//! between each), and the discriminators are `discriminators.0` (scale) and
//! `discriminators.{1..}` (periods).

use std::collections::BTreeMap;

use anyhow::{Result, bail};
use burn::{
    module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId},
    prelude::*,
};

/// A tensor's values and shape, as a state dict holds it.
#[derive(Debug, Clone, PartialEq)]
pub struct Named {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// A state dict: PyTorch name → tensor.
pub type StateDict = BTreeMap<String, Named>;

/// The PyTorch name of a module path.
pub fn torch_name(path: &str) -> String {
    let parts: Vec<&str> = path.split('.').collect();
    let mut out: Vec<String> = Vec::with_capacity(parts.len());
    let mut i = 0;
    while i < parts.len() {
        match (parts[i], parts.get(i + 1)) {
            ("flows", Some(n)) if out.last().is_some_and(|p| p == "flow") => {
                out.push("flows".into());
                out.push((n.parse::<usize>().expect("flow index") * 2).to_string());
                i += 2;
            }
            ("discriminators_s", _) => {
                out.push("discriminators".into());
                out.push("0".into());
                i += 1;
            }
            ("discriminators_p", Some(n)) => {
                out.push("discriminators".into());
                out.push((n.parse::<usize>().expect("discriminator index") + 1).to_string());
                i += 2;
            }
            (p, _) => {
                out.push(p.to_string());
                i += 1;
            }
        }
    }
    out.join(".")
}

/// Tracks the module path a visitor or mapper is at.
#[derive(Default)]
struct Path(Vec<String>);

impl Path {
    fn enter(&mut self, name: &str) {
        self.0.push(name.to_string());
    }
    fn exit(&mut self) {
        self.0.pop();
    }
    fn torch(&self) -> String {
        torch_name(&self.0.join("."))
    }
}

struct Collect {
    path: Path,
    out: StateDict,
}

impl ModuleVisitor for Collect {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.enter(name);
    }
    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.exit();
    }
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let t = param.val();
        let shape = t.dims().to_vec();
        let data = t.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 parameters");
        self.out.insert(self.path.torch(), Named { shape, data });
    }
}

/// The module's parameters as a state dict, by PyTorch name.
pub fn state_dict<M: Module>(module: &M) -> StateDict {
    let mut c = Collect { path: Path::default(), out: StateDict::new() };
    module.visit(&mut c);
    c.out
}

/// The module's parameters' PyTorch names and shapes.
pub fn shapes<M: Module>(module: &M) -> BTreeMap<String, Vec<usize>> {
    state_dict(module).into_iter().map(|(k, v)| (k, v.shape)).collect()
}

struct Load<'a> {
    path: Path,
    source: &'a StateDict,
    loaded: Vec<String>,
    problems: Vec<String>,
}

impl ModuleMapper for Load<'_> {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.enter(name);
    }
    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.exit();
    }
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let name = self.path.torch();
        let Some(src) = self.source.get(&name) else { return param };
        let (id, current, mapper) = param.consume();
        let shape = current.dims();
        let device = current.device();
        let value = if src.shape == shape {
            Tensor::<1>::from_data(TensorData::new(src.data.clone(), [src.data.len()]), &device).reshape(shape)
        } else if name == "emb_g.weight" && src.shape.len() == 2 && src.shape[1] == shape[1] {
            // load_pretrained_generator: copy the rows both have (109 vs 110 speakers).
            let rows = src.shape[0].min(shape[0]);
            let mut data = current.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32");
            data[..rows * shape[1]].copy_from_slice(&src.data[..rows * shape[1]]);
            Tensor::<1>::from_data(TensorData::new(data, [shape.iter().product::<usize>()]), &device).reshape(shape)
        } else {
            self.problems.push(format!("{name}: checkpoint has {:?}, the model {:?}", src.shape, shape.to_vec()));
            current
        };
        self.loaded.push(name);
        let value = if value.is_autodiff() { value.set_require_grad(true) } else { value };
        Param::from_mapped_value(id, value, mapper)
    }
}

/// What [`load`] did.
#[derive(Debug, Default)]
pub struct LoadReport {
    /// Model parameters the state dict did not have (they keep their values).
    pub missing: Vec<String>,
    /// State dict entries the model has no parameter for.
    pub unused: Vec<String>,
}

/// Loads `source` into `module` by PyTorch name, as `load_checkpoint` does: shapes must
/// match (the speaker table may differ in rows), absent names keep their values.
pub fn load<M: Module>(module: M, source: &StateDict) -> Result<(M, LoadReport)> {
    let names: Vec<String> = shapes(&module).into_keys().collect();
    let mut l = Load { path: Path::default(), source, loaded: Vec::new(), problems: Vec::new() };
    let module = module.map(&mut l);
    if !l.problems.is_empty() {
        bail!("shapes differ: {}", l.problems.join("; "));
    }
    let missing = names.iter().filter(|n| !l.loaded.contains(n)).cloned().collect();
    let unused = source.keys().filter(|k| !names.contains(k)).cloned().collect();
    Ok((module, LoadReport { missing, unused }))
}

struct StableIds {
    path: Path,
    salt: u64,
}

impl ModuleMapper for StableIds {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.enter(name);
    }
    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.exit();
    }
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let (_, value, mapper) = param.consume();
        let h = self.path.torch().bytes().fold(0xCBF2_9CE4_8422_2325u64 ^ self.salt, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01B3));
        Param::from_mapped_value(ParamId::from(h), value, mapper)
    }
}

/// Gives every parameter an id derived from its PyTorch name (and `salt`), so optimizer
/// state saved by one run finds its parameters in the next.
pub fn stable_ids<M: Module>(module: M, salt: u64) -> M {
    module.map(&mut StableIds { path: Path::default(), salt })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_follow_pytorch() {
        assert_eq!(torch_name("flow.flows.3.enc.in_layers.0.weight_v"), "flow.flows.6.enc.in_layers.0.weight_v");
        assert_eq!(torch_name("discriminators_s.convs.1.weight_g"), "discriminators.0.convs.1.weight_g");
        assert_eq!(torch_name("discriminators_p.7.conv_post.bias"), "discriminators.8.conv_post.bias");
        assert_eq!(torch_name("dec.resblocks.11.convs1.2.weight_v"), "dec.resblocks.11.convs1.2.weight_v");
    }
}
