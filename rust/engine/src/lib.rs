pub mod deme;
pub mod moran;

#[cfg(feature = "python")]
mod python {
    use crate::{
        deme,
        moran::{self, Rule},
    };
    use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn simulate<'py>(
        py: Python<'py>,
        indptr: PyReadonlyArray1<'py, i32>,
        indices: PyReadonlyArray1<'py, i32>,
        weights: PyReadonlyArray1<'py, f64>,
        initial: PyReadonlyArray1<'py, bool>,
        r: f64,
        update_rule: &str,
        skip_null_steps: bool,
        seeds: PyReadonlyArray1<'py, u64>,
        max_steps: u64,
    ) -> PyResult<(
        Bound<'py, PyArray1<i8>>,
        Bound<'py, PyArray1<u64>>,
        Bound<'py, PyArray1<u64>>,
    )> {
        let rule = match update_rule {
            "Bd" => Rule::Bd,
            "dB" => Rule::Db,
            "link" => Rule::Link,
            _ => match update_rule.strip_prefix("mixed:").map(str::parse::<f64>) {
                Some(Ok(q)) if 0.0 < q && q < 1.0 => Rule::Mixed(q),
                _ => {
                    return Err(PyValueError::new_err(
                        "update_rule must be 'Bd', 'dB', 'link' or 'mixed:q' with 0 < q < 1",
                    ));
                }
            },
        };
        match (rule, skip_null_steps) {
            (Rule::Db | Rule::Mixed(_), true) => {
                return Err(PyValueError::new_err("skip_null_steps is Bd and link only"));
            }
            (Rule::Link, false) => return Err(PyValueError::new_err("link needs skip_null_steps")),
            _ => {}
        }
        let (indptr, indices, weights) =
            (indptr.as_slice()?, indices.as_slice()?, weights.as_slice()?);
        let (initial, seeds) = (initial.as_slice()?, seeds.as_slice()?);
        let runs = py.detach(|| {
            moran::simulate(
                indptr,
                indices,
                weights,
                initial,
                r,
                rule,
                skip_null_steps,
                seeds,
                max_steps,
            )
        });
        Ok((
            runs.outcome.into_pyarray(py),
            runs.steps.into_pyarray(py),
            runs.n_changes.into_pyarray(py),
        ))
    }

    /// The deme model: M (shares of each deme's founders, row = source deme) as CSR, one deme per node.
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn simulate_demes<'py>(
        py: Python<'py>,
        indptr: PyReadonlyArray1<'py, i32>,
        indices: PyReadonlyArray1<'py, i32>,
        shares: PyReadonlyArray1<'py, f64>,
        initial_mutants: PyReadonlyArray1<'py, u64>,
        deme_size: u64,
        r: f64,
        seeds: PyReadonlyArray1<'py, u64>,
        max_steps: u64,
    ) -> PyResult<(
        Bound<'py, PyArray1<i8>>,
        Bound<'py, PyArray1<u64>>,
        Bound<'py, PyArray1<u64>>,
    )> {
        let (indptr, indices, shares) =
            (indptr.as_slice()?, indices.as_slice()?, shares.as_slice()?);
        let (initial_mutants, seeds) = (initial_mutants.as_slice()?, seeds.as_slice()?);
        let runs = py.detach(|| {
            let migration = deme::MigrationMatrix::from_csr(indptr, indices, shares);
            deme::simulate(&migration, initial_mutants, deme_size, r, seeds, max_steps)
        });
        Ok((
            runs.outcome.into_pyarray(py),
            runs.steps.into_pyarray(py),
            runs.n_changes.into_pyarray(py),
        ))
    }

    #[pymodule]
    fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(simulate, m)?)?;
        m.add_function(wrap_pyfunction!(simulate_demes, m)?)?;
        Ok(())
    }
}
