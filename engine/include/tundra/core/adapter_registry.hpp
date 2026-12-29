// Where model families register, and how a run finds the one for its model.
//
// A family registers once, at file scope of one of its source files:
//
//     TUNDRA_REGISTER_ADAPTER(Hy41Adapter)            // family id from capabilities()
//     TUNDRA_REGISTER_ADAPTER(hy41, Hy41Adapter)      // the same, with the id checked
//
// The adapter is built on the first lookup, not during static initialisation, so
// its constructor may use anything main() can.
//
// A static library drops an object file nothing refers to, and the registration in
// it. Link adapters as an OBJECT library or whole-archive, or name an anchor:
// TUNDRA_ADAPTER_ANCHOR(hy41) in the adapter's source file and
// TUNDRA_USE_ADAPTER(hy41) in a file that is always linked (both at file scope,
// outside any namespace).
#pragma once
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "tundra/core/capabilities.hpp"
#include "tundra/core/model_adapter.hpp"

namespace tundra::core {

class AdapterRegistry {
public:
    using Factory = std::function<std::unique_ptr<IModelAdapter>()>;

    AdapterRegistry() = default;
    AdapterRegistry(const AdapterRegistry&) = delete;
    AdapterRegistry& operator=(const AdapterRegistry&) = delete;

    // The registry of the process: the one TUNDRA_REGISTER_ADAPTER fills.
    static AdapterRegistry& instance();

    // Registers under capabilities().family_id. False, with a line in
    // registration_errors(): no adapter, an empty family id, or a family that is
    // registered already (the first one stays).
    bool register_adapter(std::shared_ptr<IModelAdapter> adapter);

    // Registers an adapter that is built on the first lookup. `expected_family`,
    // when given, must be the family id the built adapter reports. The result of a
    // deferred registration is known at that lookup: see registration_errors().
    bool register_adapter(Factory factory, std::string_view expected_family = {});

    // The adapter of a family, or nullptr. The registry owns it: the pointer stays
    // valid until unregister_adapter() or clear().
    IModelAdapter* find_by_family(std::string_view family_id) const;

    // The first adapter, in family id order, whose probe_gguf() accepts the model.
    // `gguf_arch` is general.architecture of the file, empty when it has none.
    IModelAdapter* probe_model(std::string_view gguf_arch, std::string_view model_path) const;

    // Every adapter that accepts the model, in family id order.
    std::vector<IModelAdapter*> probe_all(std::string_view gguf_arch, std::string_view model_path) const;

    std::vector<std::string> families() const;              // sorted
    std::size_t size() const;
    std::vector<std::string> registration_errors() const;   // what a registration refused, in order

    bool unregister_adapter(std::string_view family_id);
    void clear();

private:
    struct Entry {
        std::string family;
        std::shared_ptr<IModelAdapter> adapter;
    };
    struct Pending {
        Factory factory;
        std::string expected_family;
    };

    bool insert_locked(std::shared_ptr<IModelAdapter> adapter, std::string_view expected_family) const;
    void build_pending_locked() const;

    // Lookups build the deferred adapters, so the state is mutable under the lock.
    // Recursive: an adapter's constructor may look at the registry.
    mutable std::recursive_mutex mutex_;
    mutable std::vector<Entry> entries_;       // sorted by family
    mutable std::vector<Pending> pending_;
    mutable std::vector<std::string> errors_;
};

// One model, one adapter, one config: what a session is opened with.
struct SessionRoute {
    IModelAdapter* adapter = nullptr;
    ModelCapabilities capabilities{};
    // The config the session runs with: the mode follows the degrees, --specdec
    // auto is the model's own drafter, a capability the model lacks is off, and the
    // picture reader beside the model is found when vision is on.
    ExecutionConfig config;
    EnabledCapabilities enabled{};
    std::string gguf_arch;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
    bool ok() const noexcept { return adapter != nullptr && errors.empty(); }
};

// general.architecture of a GGUF file. Empty optional: not a GGUF file, or it names none.
std::optional<std::string> read_gguf_architecture(std::string_view path);

// meta.model.model_type of a FITQ 2.0 checkpoint directory/manifest or deprecated FITQ 1.0 .fitq file.
// Empty optional: not a FITQ checkpoint, or it names no model_type.
std::optional<std::string> read_fitq_architecture(std::string_view path);

// Finds the adapter and settles the config. `family_hint` names the family when
// the caller knows it (a per-family program); without it the registered adapters
// are asked to recognise `requested.model_path`.
SessionRoute route_session(const ExecutionConfig& requested, std::string_view family_hint = {},
                           const AdapterRegistry& registry = AdapterRegistry::instance());

// The same for a caller that already holds its adapter.
SessionRoute route_session(const ExecutionConfig& requested, IModelAdapter& adapter);

// Opens the session of a route that is ok(); nullptr otherwise. `context.config`
// is pointed at `route.config`, so the route must outlive the session.
std::unique_ptr<IModelSession> open_session(const SessionRoute& route, RuntimeContext context = {});

namespace detail {
struct AdapterRegistrar {
    AdapterRegistrar(const char* family_text, AdapterRegistry::Factory factory);
};
} // namespace detail

} // namespace tundra::core

#define TUNDRA_DETAIL_CAT2(a, b) a##b
#define TUNDRA_DETAIL_CAT(a, b) TUNDRA_DETAIL_CAT2(a, b)
#define TUNDRA_DETAIL_EXPAND(x) x
#define TUNDRA_DETAIL_PICK(first, second, name, ...) name
#define TUNDRA_DETAIL_REGISTER(family_text, AdapterType)                                                    \
    namespace {                                                                                               \
    const ::tundra::core::detail::AdapterRegistrar TUNDRA_DETAIL_CAT(tundra_adapter_registrar_, __LINE__){ \
        family_text, []() -> std::unique_ptr<::tundra::core::IModelAdapter> {                               \
            return std::make_unique<AdapterType>();                                                           \
        }};                                                                                                   \
    }
#define TUNDRA_DETAIL_REGISTER_1(AdapterType) TUNDRA_DETAIL_REGISTER("", AdapterType)
#define TUNDRA_DETAIL_REGISTER_2(family, AdapterType) TUNDRA_DETAIL_REGISTER(#family, AdapterType)

// TUNDRA_REGISTER_ADAPTER(AdapterType) or TUNDRA_REGISTER_ADAPTER(family, AdapterType).
// `family` is a bare word or a string literal. Safe from any number of source files
// and threads: the registry is built on first use and guarded by a lock.
#define TUNDRA_REGISTER_ADAPTER(...)                                                              \
    TUNDRA_DETAIL_EXPAND(TUNDRA_DETAIL_PICK(__VA_ARGS__, TUNDRA_DETAIL_REGISTER_2,            \
                                                TUNDRA_DETAIL_REGISTER_1, unused)(__VA_ARGS__))

#define TUNDRA_ADAPTER_ANCHOR(name) \
    int TUNDRA_DETAIL_CAT(tundra_adapter_anchor_, name)() { return 1; }
#define TUNDRA_USE_ADAPTER(name)                                \
    int TUNDRA_DETAIL_CAT(tundra_adapter_anchor_, name)();    \
    namespace {                                                   \
    [[maybe_unused]] const int TUNDRA_DETAIL_CAT(tundra_adapter_use_, name) = \
        TUNDRA_DETAIL_CAT(tundra_adapter_anchor_, name)();    \
    }
