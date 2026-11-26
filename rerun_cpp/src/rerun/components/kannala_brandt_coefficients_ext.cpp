#include "kannala_brandt_coefficients.hpp"

// Uncomment for better auto-complete while editing the extension.
// #define EDIT_EXTENSION

namespace rerun {
    namespace components {

#ifdef EDIT_EXTENSION
#define KannalaBrandtCoefficients KannalaBrandtCoefficientsExt

        struct KannalaBrandtCoefficientsExt {
            rerun::encodings::Vec4D coefficients;

            // <CODEGEN_COPY_TO_HEADER>

            /// Construct from the coefficients `k1, k2, k3, k4`.
            KannalaBrandtCoefficients(float k1, float k2, float k3, float k4)
                : coefficients{k1, k2, k3, k4} {}

            // </CODEGEN_COPY_TO_HEADER>
        };

#undef KannalaBrandtCoefficients
#endif
    } // namespace components
} // namespace rerun
