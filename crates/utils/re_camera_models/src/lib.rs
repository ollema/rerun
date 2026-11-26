//! Camera lens models, such as Kannala-Brandt (`OpenCV` fisheye) projection and unprojection.
//!
//! All math is done in `f64`, in camera space with the RDF convention:
//! X points right, Y down and Z forward along the optical axis.
//! Image points are given in normalized image coordinates, i.e. before the intrinsic matrix K is applied:
//! the pixel of a normalized point `(x, y)` is `(fx·x + cx, fy·y + cy)`.

mod incidence;
mod kannala_brandt;
mod polynomial;

pub use self::incidence::{boundary_crossing, incidence_angle};
pub use self::kannala_brandt::{KannalaBrandt, NonFiniteCoefficientsError};
