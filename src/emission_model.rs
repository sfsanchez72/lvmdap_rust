//! In-memory emission system assembled by ConfigEmissionModel.add_model.
use crate::emission_config::vectorize_pars;
use crate::emission_links::{correct_guess, set_linkings, LinkError};

#[derive(Clone, Debug)]
pub struct EmissionModels {
    pub filename: Option<std::path::PathBuf>,
    pub verbose: bool,
    pub chi_goal: f64,
    pub chi_step: f64,
    pub types: Vec<String>,
    pub guess: Vec<Vec<f64>>,
    pub to_fit: Vec<Vec<bool>>,
    pub lower: Vec<Vec<f64>>,
    pub upper: Vec<Vec<f64>>,
    pub links: Vec<Vec<i64>>,
    pub ea: Vec<Vec<f64>>,
    pub free: usize,
    pub fields: Vec<(String, Vec<String>)>,
    pub boundaries: Option<(Vec<f64>, Vec<f64>)>,
}

#[derive(Debug, PartialEq)]
pub enum ModelError {
    File(std::io::ErrorKind),
    Shape,
    UnknownModel,
    Link(LinkError),
}

impl Default for EmissionModels {
    fn default() -> Self {
        Self {
            filename: None, verbose: false, chi_goal: 0.5, chi_step: 0.1,
            types: vec![], guess: vec![], to_fit: vec![], lower: vec![], upper: vec![],
            links: vec![], ea: vec![], free: 0, fields: vec![], boundaries: None,
        }
    }
}

impl EmissionModels {
    /// ConfigEmissionModel.__init__. A file header overrides both chi arguments.
    pub fn new(
        filename: Option<&std::path::Path>, chi_goal: f64, chi_step: f64, verbose: bool,
    ) -> Result<Self, ModelError> {
        let Some(path) = filename else {
            return Ok(Self { chi_goal, chi_step, verbose, ..Self::default() });
        };
        let text = std::fs::read_to_string(path).map_err(|e| ModelError::File(e.kind()))?;
        let mut model = Self::load_config(&text)?.0;
        model.filename = Some(path.to_owned());
        model.verbose = verbose;
        if verbose {
            // _load prints its header token string unchanged (gas_tools.py:282-284),
            // before __init__ corrects guesses and resolves links.
            let token = text.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("");
            println!("{token} models to fit");
            println!("{} free parameters", model.free);
        }
        model.finish_load()?;
        Ok(model)
    }

    /// Correct all rows before resolving links, including links to later models.
    pub fn from_text(text: &str) -> Result<Self, ModelError> {
        let mut model = Self::load_config(text)?.0;
        model.finish_load()?;
        Ok(model)
    }

    /// __init__ after _load: _correct_guess, then the boundaries attribute.
    fn finish_load(&mut self) -> Result<(), ModelError> {
        let model = self;
        let types: Vec<_> = model.types.iter().map(String::as_str).collect();
        model.guess = correct_guess(
            &mut model.guess, &types, &model.to_fit, &model.links, &model.lower, &model.upper,
        ).map_err(ModelError::Link)?;
        model.refresh_boundaries()
    }

    /// Append a production configuration row. The caller observes the clamped
    /// guess, while the stored row subsequently receives the resolved link values.
    pub fn add_model(
        &mut self, kind: &str, guess: &mut [f64], fit: Vec<bool>, lower: Vec<f64>,
        upper: Vec<f64>, links: Vec<i64>, n_pars: usize,
    ) -> Result<(), ModelError> {
        if [fit.len(), lower.len(), upper.len(), links.len()].iter().any(|&n| n != guess.len()) {
            return Err(ModelError::Shape);
        }
        self.free += fit.iter().zip(&links).filter(|(fit, link)| **fit && **link == -1).count();
        self.types.push(kind.to_owned());
        self.guess.push(guess.to_vec());
        self.to_fit.push(fit);
        self.lower.push(lower);
        self.upper.push(upper);
        self.links.push(links);
        self.ea.push(vec![0.; n_pars]);
        self.register_fields(kind, n_pars)?;
        let types: Vec<_> = self.types.iter().map(String::as_str).collect();
        let linked = correct_guess(&mut self.guess, &types, &self.to_fit, &self.links, &self.lower, &self.upper);
        guess.copy_from_slice(self.guess.last().unwrap());
        self.guess = linked.map_err(ModelError::Link)?;
        self.refresh_boundaries()?;
        // gas_tools.py:321-323, after the boundaries attribute is rebuilt.
        if self.verbose {
            println!("{} models to fit", self.types.len());
            println!("{} free parameters", self.free);
        }
        Ok(())
    }

    fn register_fields(&mut self, kind: &str, n_pars: usize) -> Result<(), ModelError> {
        if !self.fields.iter().any(|(name, _)| name == kind) {
            let fields = match kind {
                "eline" => ["central_wavelength", "flux", "sigma", "v0"].map(String::from).to_vec(),
                "poly1d" => (0..n_pars).map(|i| format!("coeff{i}")).collect(),
                _ => return Err(ModelError::UnknownModel),
            };
            self.fields.push((kind.to_owned(), fields));
        }
        Ok(())
    }

    /// Read the legacy text format before the constructor resolves any links.
    pub fn load_config(text: &str) -> Result<(Self, f64, f64), ModelError> {
        let mut lines = text.lines();
        let header: Vec<_> = lines.next().unwrap_or("").split_whitespace().collect();
        let [_, count, goal, step] = header.as_slice() else { return Err(ModelError::Shape) };
        let count = count.parse::<usize>().map_err(|_| ModelError::Shape)?;
        let number = |s: &str| s.parse::<f64>().map_err(|_| ModelError::Shape);
        let (goal, step) = (number(goal)?, number(step)?);
        let mut model = Self { chi_goal: goal, chi_step: step, ..Self::default() };
        for _ in 0..count {
            let kind = lines.next().ok_or(ModelError::Shape)?.trim();
            model.register_fields(kind, 9)?;
            model.types.push(kind.to_owned());
            let mut guess = Vec::new();
            let mut fit = Vec::new();
            let mut lower = Vec::new();
            let mut upper = Vec::new();
            let mut links = Vec::new();
            while guess.len() < 9 {
                let Some(line) = lines.next() else { break };
                let data = line.split('#').next().unwrap().trim();
                if data.is_empty() { continue; }
                let cols: Vec<_> = data.split_whitespace().collect();
                let [g, f, a, b, l] = cols.as_slice() else { return Err(ModelError::Shape) };
                guess.push(number(g)?);
                fit.push(f.parse::<i64>().map_err(|_| ModelError::Shape)? != 0);
                lower.push(number(a)?);
                upper.push(number(b)?);
                links.push(l.parse::<i64>().map_err(|_| ModelError::Shape)?);
            }
            model.free += fit.iter().zip(&links).filter(|(f,l)| **f && **l == -1).count();
            model.guess.push(guess);
            model.to_fit.push(fit);
            model.lower.push(lower);
            model.upper.push(upper);
            model.links.push(links);
            model.ea.push(vec![0.; 9]);
        }
        Ok((model, goal, step))
    }

    fn refresh_boundaries(&mut self) -> Result<(), ModelError> {
        let flatten = |rows: &[Vec<f64>]| vectorize_pars(rows, &self.to_fit, &self.links, true)
            .map_err(|_| ModelError::Shape);
        self.boundaries = Some((flatten(&self.lower)?, flatten(&self.upper)?));
        Ok(())
    }

    /// Update the free, unlinked bounds in each paired row, then rebuild boundaries.
    pub fn update_ranges(
        &mut self, min_values: Option<&[Vec<f64>]>, max_values: Option<&[Vec<f64>]>,
    ) -> Result<(), ModelError> {
        let rows = self.lower.len()
            .min(self.upper.len()).min(self.to_fit.len()).min(self.links.len())
            .min(min_values.map_or(usize::MAX, |v| v.len()))
            .min(max_values.map_or(usize::MAX, |v| v.len()));
        for i in 0..rows {
            let mask = &self.to_fit[i];
            let links = &self.links[i];
            if mask.len() != links.len() {
                return Err(ModelError::Shape);
            }
            for (bounds, values) in [(&mut self.lower[i], min_values), (&mut self.upper[i], max_values)] {
                if bounds.len() != mask.len() || values.is_some_and(|v| v[i].len() != mask.len()) {
                    return Err(ModelError::Shape);
                }
                if let Some(values) = values {
                    for j in 0..mask.len() {
                        if mask[j] && links[j] == -1 {
                            bounds[j] = values[i][j];
                        }
                    }
                }
            }
        }
        self.refresh_boundaries()
    }

    /// Replace fitted parameters in a copy of the placeholder and resolve links.
    pub fn get_updated_guess(
        &mut self, new_guess: &[Vec<f64>], placeholder: Option<&[Vec<f64>]>, inplace: bool,
    ) -> Result<Vec<Vec<f64>>, ModelError> {
        let source = placeholder.unwrap_or(&self.guess);
        let mut updated = Vec::new();
        for (((row, mask), links), values) in source.iter().zip(&self.to_fit).zip(&self.links).zip(new_guess) {
            if row.len() != mask.len() || mask.len() != links.len() {
                return Err(ModelError::Shape);
            }
            let mut row = row.clone();
            let mut fitted = row.iter_mut().zip(mask).zip(links)
                .filter_map(|((v, fit), link)| (*fit && *link == -1).then_some(v));
            if let [single] = values.as_slice() {
                fitted.for_each(|v| *v = *single);
            } else {
                for &value in values {
                    *fitted.next().ok_or(ModelError::Shape)? = value;
                }
                if fitted.next().is_some() {
                    return Err(ModelError::Shape);
                }
            }
            updated.push(row);
        }
        let types: Vec<_> = self.types.iter().map(String::as_str).collect();
        let result = set_linkings(&updated, &types, &self.links, &self.lower, &self.upper)
            .map_err(ModelError::Link)?;
        if inplace {
            self.guess.clone_from(&result);
        }
        Ok(result)
    }

    pub fn randomize_guess(
        &self, parameters: Option<&mut [Vec<f64>]>, rng: &mut crate::rng::LegacyRandomState,
    ) -> Result<Vec<Vec<f64>>, ModelError> {
        let mut copy;
        let rows = match parameters {
            Some(rows) => rows,
            None => {
                copy = self.guess.clone();
                &mut copy[..]
            }
        };
        let count = rows.len().min(self.lower.len()).min(self.upper.len())
            .min(self.to_fit.len()).min(self.links.len());
        for (i, row) in rows[..count].iter_mut().enumerate() {
            if [self.lower[i].len(), self.upper[i].len(), self.to_fit[i].len(), self.links[i].len()]
                .iter().any(|&n| n != row.len()) {
                return Err(ModelError::Shape);
            }
            for (j, v) in row.iter_mut().enumerate() {
                if self.to_fit[i][j] && self.links[i][j] == -1 {
                    let lo = self.lower[i][j];
                    *v = lo + rng.random_sample() * (self.upper[i][j] - lo);
                }
            }
        }
        Ok(rows[..count].to_vec())
    }

    pub fn check_par_fit(&self, model_type: &str, index: isize) -> Result<bool, ModelError> {
        fn at<T>(row: &[T], index: isize) -> Result<&T, ModelError> {
            let i = if index < 0 { row.len().checked_add_signed(index) } else { Some(index as usize) };
            i.and_then(|j| row.get(j)).ok_or(ModelError::Shape)
        }
        let mut any = false;
        for ((model, fit), links) in self.types.iter().zip(&self.to_fit).zip(&self.links) {
            if *at(links, index)? == -1 && model == model_type {
                any |= *at(fit, index)?;
            }
        }
        Ok(any)
    }
}
