// Host codebook accessors for the sm86 runner's CPU embedding fallback.
// The tables come from the shared generated GGUF codebook header.

#include "../../../nc_iq_tables.hpp"

namespace glimmer {

const uint32_t* host_iq3xxs_grid() {
    return strata::nemochonk::iq::iq3xxs_grid;
}

const uint8_t* host_ksigns_iq2xs() {
    return strata::nemochonk::iq::ksigns_iq2xs;
}

}  // namespace glimmer
