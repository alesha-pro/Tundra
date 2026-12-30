// The product's public name and release number, as `--version` prints them.
// The engine's own build number (STRATA_VERSION, the CMake project version) is
// a different thing: the Terminal compares it with what a model needs, so it
// stays in INFO and BUILD.json and is not shown to people.
// brand/brand.json carries the same two values (downstream/ci/test_product_version.py).
#pragma once
#define TUNDRA_PRODUCT "tundra"
#define TUNDRA_PRODUCT_VERSION "0.2.2"
