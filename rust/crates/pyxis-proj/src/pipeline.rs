//! Composable transformation pipelines with `push`/`pop` stack support.

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::PyxisProjError;
use crate::coord::{Coord, Coord4D, CoordBatchMut, CoordBufferMut, Direction, SoaTile, TILE_LEN};
use crate::op::Operation;
use crate::parse::proj_str;

/// Axis mask selecting which coordinate components `+proj=push` / `+proj=pop`
/// save or restore.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct StackMask {
    /// Save/restore `x` (`v_1`).
    pub x: bool,
    /// Save/restore `y` (`v_2`).
    pub y: bool,
    /// Save/restore `z` (`v_3`).
    pub z: bool,
    /// Save/restore `t` (`v_4`).
    pub t: bool,
}

impl StackMask {
    /// Returns a mask with all axes disabled.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            x: false,
            y: false,
            z: false,
            t: false,
        }
    }
}

/// A single step in a [`Pipeline`].
#[derive(Debug, Clone)]
pub enum PipelineStep {
    /// Execute an [`Operation`] in `direction`.
    Op {
        /// The operation instance.
        op: Arc<dyn Operation>,
        /// Execution direction.
        direction: Direction,
    },
    /// Save selected coordinate components onto the pipeline stack.
    Push(StackMask),
    /// Restore selected coordinate components from the pipeline stack.
    Pop(StackMask),
}

/// Ordered sequence of transformation steps executed on scalar, SoA, or AoS
/// coordinates.
#[derive(Debug, Clone, Default)]
pub struct Pipeline {
    steps: Vec<PipelineStep>,
    has_stack_ops: bool,
}

impl Pipeline {
    /// Creates an empty [`Pipeline`] (identity).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            steps: Vec::new(),
            has_stack_ops: false,
        }
    }

    /// Parses a PROJ string (`+proj=pipeline +step ...` or a single `+proj=...`
    /// step) into a [`Pipeline`].
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] if parsing or operation construction fails.
    pub fn from_proj_str(s: &str) -> Result<Self, PyxisProjError> { proj_str::parse_pipeline(s) }

    /// Appends a forward operation step.
    #[must_use]
    pub fn then(mut self, op: impl Operation + 'static) -> Self {
        self.push_op(Arc::new(op), Direction::Forward);
        self
    }

    /// Appends an inverse operation step.
    #[must_use]
    pub fn then_inverse(mut self, op: impl Operation + 'static) -> Self {
        self.push_op(Arc::new(op), Direction::Inverse);
        self
    }

    /// Appends an operation step with explicit direction.
    pub fn push_op(&mut self, op: Arc<dyn Operation>, direction: Direction) {
        self.steps.push(PipelineStep::Op { op, direction });
    }

    /// Appends a `push` stack step.
    pub fn push_stack(&mut self, mask: StackMask) {
        self.has_stack_ops = true;
        self.steps.push(PipelineStep::Push(mask));
    }

    /// Appends a `pop` stack step.
    pub fn pop_stack(&mut self, mask: StackMask) {
        self.has_stack_ops = true;
        self.steps.push(PipelineStep::Pop(mask));
    }

    /// Returns the steps in this pipeline.
    #[must_use]
    pub fn steps(&self) -> &[PipelineStep] { &self.steps }

    /// Transforms a single coordinate in the forward direction.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] if any step fails or the stack underflows.
    pub fn transform<C: Coord>(&self, coord: C) -> Result<C, PyxisProjError> {
        let out = self.run_one(coord.to_coord4d(), Direction::Forward)?;
        Ok(C::from_coord4d(out))
    }

    /// Transforms a single coordinate in the inverse direction.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] if any step fails or the stack underflows.
    pub fn inverse<C: Coord>(&self, coord: C) -> Result<C, PyxisProjError> {
        let out = self.run_one(coord.to_coord4d(), Direction::Inverse)?;
        Ok(C::from_coord4d(out))
    }

    /// Transforms a mutable coordinate buffer in-place in the forward
    /// direction.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] on mismatched SoA lengths or step failure.
    pub fn transform_mut<B: CoordBufferMut + ?Sized>(
        &self,
        coords: &mut B,
    ) -> Result<(), PyxisProjError> {
        self.run_mut(coords, Direction::Forward)
    }

    /// Transforms a mutable coordinate buffer in-place in the inverse
    /// direction.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] on mismatched SoA lengths or step failure.
    pub fn inverse_mut<B: CoordBufferMut + ?Sized>(
        &self,
        coords: &mut B,
    ) -> Result<(), PyxisProjError> {
        self.run_mut(coords, Direction::Inverse)
    }

    /// Returns a lazy iterator transforming each coordinate in the forward
    /// direction.
    pub fn transform_iter<'a, I, C>(
        &'a self,
        iter: I,
    ) -> impl Iterator<Item = Result<C, PyxisProjError>> + 'a
    where
        I: IntoIterator<Item = C>,
        I::IntoIter: 'a,
        C: Coord,
    {
        iter.into_iter().map(|c| self.transform(c))
    }

    /// Returns a lazy iterator transforming each coordinate in the inverse
    /// direction.
    pub fn inverse_iter<'a, I, C>(
        &'a self,
        iter: I,
    ) -> impl Iterator<Item = Result<C, PyxisProjError>> + 'a
    where
        I: IntoIterator<Item = C>,
        I::IntoIter: 'a,
        C: Coord,
    {
        iter.into_iter().map(|c| self.inverse(c))
    }

    fn run_one(&self, mut c: Coord4D, dir: Direction) -> Result<Coord4D, PyxisProjError> {
        const MAX_STACK: usize = 16;
        let mut stack = [Coord4D::default(); MAX_STACK];
        let mut sp = 0usize;

        let iter: alloc::vec::Vec<&PipelineStep> = match dir {
            Direction::Forward => self.steps.iter().collect(),
            Direction::Inverse => self.steps.iter().rev().collect(),
        };

        for step in iter {
            match step {
                PipelineStep::Op { op, direction } => {
                    let eff = match dir {
                        Direction::Forward => *direction,
                        Direction::Inverse => direction.inverted(),
                    };
                    c = match eff {
                        Direction::Forward => op.forward_one(c)?,
                        Direction::Inverse => op.inverse_one(c)?,
                    };
                }
                PipelineStep::Push(mask) => match dir {
                    Direction::Forward => {
                        if sp >= MAX_STACK {
                            return Err(PyxisProjError::InvalidParameter {
                                param: "push",
                                reason: "pipeline stack depth exceeded".into(),
                            });
                        }
                        stack[sp] = c;
                        sp += 1;
                    }
                    Direction::Inverse => {
                        if sp == 0 {
                            return Err(PyxisProjError::PipelineStackUnderflow);
                        }
                        sp -= 1;
                        apply_mask(&mut c, stack[sp], *mask);
                    }
                },
                PipelineStep::Pop(mask) => match dir {
                    Direction::Forward => {
                        if sp == 0 {
                            return Err(PyxisProjError::PipelineStackUnderflow);
                        }
                        sp -= 1;
                        apply_mask(&mut c, stack[sp], *mask);
                    }
                    Direction::Inverse => {
                        if sp >= MAX_STACK {
                            return Err(PyxisProjError::InvalidParameter {
                                param: "pop",
                                reason: "pipeline stack depth exceeded".into(),
                            });
                        }
                        stack[sp] = c;
                        sp += 1;
                    }
                },
            }
        }
        Ok(c)
    }

    fn run_mut<B: CoordBufferMut + ?Sized>(
        &self,
        coords: &mut B,
        dir: Direction,
    ) -> Result<(), PyxisProjError> {
        let len = coords.coord_len()?;
        if len == 0 || self.steps.is_empty() {
            return Ok(());
        }

        if let Some(mut batch) = coords.as_soa_mut() {
            if !self.has_stack_ops {
                return self.run_batch_no_stack(&mut batch, dir);
            }
            let mut offset = 0;
            while offset < len {
                let end = (offset + TILE_LEN).min(len);
                let mut sub = batch.slice_mut(offset, end);
                self.run_batch_with_stack(&mut sub, dir)?;
                offset = end;
            }
            return Ok(());
        }

        let mut tile = SoaTile::new();
        let mut offset = 0;
        while offset < len {
            let n = coords.load_tile(offset, &mut tile);
            let mut batch = tile.as_batch_mut(n);
            if self.has_stack_ops {
                self.run_batch_with_stack(&mut batch, dir)?;
            } else {
                self.run_batch_no_stack(&mut batch, dir)?;
            }
            coords.store_tile(offset, &tile, n);
            offset += n;
        }
        Ok(())
    }

    fn run_batch_no_stack(
        &self,
        batch: &mut CoordBatchMut<'_>,
        dir: Direction,
    ) -> Result<(), PyxisProjError> {
        match dir {
            Direction::Forward => {
                for step in &self.steps {
                    if let PipelineStep::Op { op, direction } = step {
                        match direction {
                            Direction::Forward => op.forward_batch(batch)?,
                            Direction::Inverse => op.inverse_batch(batch)?,
                        }
                    }
                }
            }
            Direction::Inverse => {
                for step in self.steps.iter().rev() {
                    if let PipelineStep::Op { op, direction } = step {
                        match direction.inverted() {
                            Direction::Forward => op.forward_batch(batch)?,
                            Direction::Inverse => op.inverse_batch(batch)?,
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn run_batch_with_stack(
        &self,
        batch: &mut CoordBatchMut<'_>,
        dir: Direction,
    ) -> Result<(), PyxisProjError> {
        const MAX_STACK: usize = 8;
        let n = batch.len();
        let mut stack_x = [[0.0; TILE_LEN]; MAX_STACK];
        let mut stack_y = [[0.0; TILE_LEN]; MAX_STACK];
        let mut stack_z = [[0.0; TILE_LEN]; MAX_STACK];
        let mut stack_t = [[f64::INFINITY; TILE_LEN]; MAX_STACK];
        let mut sp = 0usize;

        let iter: Vec<&PipelineStep> = match dir {
            Direction::Forward => self.steps.iter().collect(),
            Direction::Inverse => self.steps.iter().rev().collect(),
        };

        for step in iter {
            match step {
                PipelineStep::Op { op, direction } => {
                    let eff = match dir {
                        Direction::Forward => *direction,
                        Direction::Inverse => direction.inverted(),
                    };
                    match eff {
                        Direction::Forward => op.forward_batch(batch)?,
                        Direction::Inverse => op.inverse_batch(batch)?,
                    }
                }
                PipelineStep::Push(mask) => match dir {
                    Direction::Forward => {
                        push_batch(
                            batch,
                            &mut stack_x,
                            &mut stack_y,
                            &mut stack_z,
                            &mut stack_t,
                            &mut sp,
                            n,
                        )?;
                    }
                    Direction::Inverse => {
                        pop_batch(
                            batch,
                            &stack_x,
                            &stack_y,
                            &stack_z,
                            &stack_t,
                            &mut sp,
                            n,
                            *mask,
                        )?;
                    }
                },
                PipelineStep::Pop(mask) => match dir {
                    Direction::Forward => {
                        pop_batch(
                            batch,
                            &stack_x,
                            &stack_y,
                            &stack_z,
                            &stack_t,
                            &mut sp,
                            n,
                            *mask,
                        )?;
                    }
                    Direction::Inverse => {
                        push_batch(
                            batch,
                            &mut stack_x,
                            &mut stack_y,
                            &mut stack_z,
                            &mut stack_t,
                            &mut sp,
                            n,
                        )?;
                    }
                },
            }
        }
        Ok(())
    }
}

#[inline]
const fn apply_mask(dst: &mut Coord4D, saved: Coord4D, mask: StackMask) {
    if mask.x {
        dst.x = saved.x;
    }
    if mask.y {
        dst.y = saved.y;
    }
    if mask.z {
        dst.z = saved.z;
    }
    if mask.t {
        dst.t = saved.t;
    }
}

fn push_batch<const MAX_STACK: usize>(
    batch: &CoordBatchMut<'_>,
    stack_x: &mut [[f64; TILE_LEN]; MAX_STACK],
    stack_y: &mut [[f64; TILE_LEN]; MAX_STACK],
    stack_z: &mut [[f64; TILE_LEN]; MAX_STACK],
    stack_t: &mut [[f64; TILE_LEN]; MAX_STACK],
    sp: &mut usize,
    n: usize,
) -> Result<(), PyxisProjError> {
    if *sp >= MAX_STACK {
        return Err(PyxisProjError::InvalidParameter {
            param: "push",
            reason: "pipeline stack depth exceeded".into(),
        });
    }
    stack_x[*sp][..n].copy_from_slice(&batch.x[..n]);
    stack_y[*sp][..n].copy_from_slice(&batch.y[..n]);
    if let Some(z) = batch.z.as_deref() {
        stack_z[*sp][..n].copy_from_slice(&z[..n]);
    }
    if let Some(t) = batch.t.as_deref() {
        stack_t[*sp][..n].copy_from_slice(&t[..n]);
    }
    *sp += 1;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn pop_batch<const MAX_STACK: usize>(
    batch: &mut CoordBatchMut<'_>,
    stack_x: &[[f64; TILE_LEN]; MAX_STACK],
    stack_y: &[[f64; TILE_LEN]; MAX_STACK],
    stack_z: &[[f64; TILE_LEN]; MAX_STACK],
    stack_t: &[[f64; TILE_LEN]; MAX_STACK],
    sp: &mut usize,
    n: usize,
    mask: StackMask,
) -> Result<(), PyxisProjError> {
    if *sp == 0 {
        return Err(PyxisProjError::PipelineStackUnderflow);
    }
    *sp -= 1;
    if mask.x {
        batch.x[..n].copy_from_slice(&stack_x[*sp][..n]);
    }
    if mask.y {
        batch.y[..n].copy_from_slice(&stack_y[*sp][..n]);
    }
    if mask.z
        && let Some(z) = batch.z.as_deref_mut()
    {
        z[..n].copy_from_slice(&stack_z[*sp][..n]);
    }
    if mask.t
        && let Some(t) = batch.t.as_deref_mut()
    {
        t[..n].copy_from_slice(&stack_t[*sp][..n]);
    }
    Ok(())
}
