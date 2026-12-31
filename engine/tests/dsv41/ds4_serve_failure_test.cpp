// engine/tests/dsv41/ds4_serve_failure_test.cpp
// What a client of ds4_main.cpp reads when a step of the model fails in the middle of an answer.  A failed read ends the request with an ERR line
// and drops its conversation: "DONE ... cancel" alone would pass the text so far for the answer, and the next request would reuse the damage.
// A lost launch is a fatal GPU error: the program ends with exit code 3.
// No GPU and no weights: the Model below is a stand-in.  Each token is a fixed function of the conversation, and the third step that has every
// request in it fails with g_error.  Only what these requests reach is defined, CMake lets the rest of Model stay undefined.
#define main ds4_main
#include "ds4_main.cpp"
#undef main

#include <array>
#include <sys/wait.h>

namespace {
int g_requests = 0, g_steps = 0;
std::string g_error;   // empty: nothing fails

bool step_fails(int conversations, std::string& err) {
    usleep(1000);   // (time for the second request to join the first)
    if (g_error.empty() || conversations != g_requests || ++g_steps != 3) return false;
    err = g_error;
    return true;
}
int next_token(const std::vector<int32_t>& conversation) {
    uint64_t h = 1469598103934665603ull;
    for (const int32_t t : conversation) h = (h ^ (uint64_t) t) * 1099511628211ull;
    return 100 + (int) (h % 5000);
}
}  // namespace

namespace strata::ds4 {
struct Model::Impl {
    struct Conversation {
        std::vector<int32_t> tokens;
        std::array<int64_t, 2> kept{-1, -1};   // the positions of its two checkpoints
    };
    std::vector<Conversation> all;
    std::vector<int> rows;   // the conversations of the last multi step
    int64_t context = 0;
    int bound = 0, fed = 0;
    Stats stats;
    Conversation& now() { return all[(size_t) bound]; }
};
Model::Model() : p_(new Impl) {}
Model::~Model() = default;
bool Model::load(const Options& o, std::string&) {
    p_->context = o.max_context;
    p_->all.resize((size_t) std::max(1, o.seqs));
    return true;
}
bool Model::step(int token, bool, std::string& err) {
    if (step_fails(1, err)) return false;
    p_->now().tokens.push_back(token);
    return true;
}
bool Model::step_multi(const int* seqs, const int* tokens, int n, std::string& err) {
    if (step_fails(n, err)) return false;
    p_->rows.assign(seqs, seqs + n);
    for (int i = 0; i < n; ++i) p_->all[(size_t) seqs[i]].tokens.push_back(tokens[i]);
    return true;
}
int Model::sample(float, float, int, float, uint64_t, uint64_t) { return next_token(p_->now().tokens); }
int Model::sample_multi(int row, float, float, int, float, uint64_t, uint64_t) {
    return next_token(p_->all[(size_t) p_->rows[(size_t) row]].tokens);
}
bool Model::feed_mark(const int* tokens, int n, int, int slot, std::string&) {
    std::vector<int32_t>& t = p_->now().tokens;
    t.insert(t.end(), tokens, tokens + n - 1);
    checkpoint(slot);
    t.push_back(tokens[n - 1]);
    p_->fed = n;
    return true;
}
void Model::checkpoint(int slot) { p_->now().kept[(size_t) slot] = pos(); }
int64_t Model::restorable(int64_t limit) const {
    int64_t best = -1;
    for (const int64_t k : p_->now().kept)
        if (k <= limit) best = std::max(best, k);
    return best;
}
bool Model::restore(int64_t limit) {
    const int64_t k = restorable(limit);
    if (k >= 0) p_->now().tokens.resize((size_t) k);
    return k >= 0;
}
void Model::reset() { p_->now() = {}; }
int64_t Model::pos() const { return (int64_t) p_->now().tokens.size(); }
const std::vector<int32_t>& Model::tokens() const { return p_->now().tokens; }
int64_t Model::max_context() const { return p_->context; }
int Model::vocab() const { return 129280; }
int Model::fed() const { return p_->fed; }
int Model::seq_count() const { return (int) p_->all.size(); }
void Model::seq_bind(int s) { p_->bound = s; }
int Model::seq_bound() const { return p_->bound; }
int64_t Model::seq_pos(int s) const { return (int64_t) p_->all[(size_t) s].tokens.size(); }
const std::vector<int32_t>& Model::seq_tokens(int s) const { return p_->all[(size_t) s].tokens; }
const Stats& Model::stats() const { return p_->stats; }
int Model::feed_unit() const { return 16; }
int Model::verify_max() const { return 16; }
int Model::draft_block() const { return 0; }
int Model::prompt_chunk() const { return 0; }
int Model::marks_cap() const { return 0; }
int Model::image_token() const { return -1; }
bool Model::is_tight_vram() const { return false; }
bool Model::cancelled() const { return false; }
bool Model::router_nonfinite() { return false; }
uint64_t Model::lora_digest() const { return 0; }
size_t Model::lora_loaded_count() const { return 0; }
std::vector<float> Model::lora_default_scales() const { return {}; }
std::string Model::slot_identity() const { return {}; }
std::string Model::describe() const { return "stand-in"; }
std::vector<std::string> Model::info_lines() const { return {}; }
void Model::set_penalties(int, float, float, float) {}
void Model::set_progress(std::function<void(int64_t)>) {}
void Model::set_cancel(std::function<bool()>) {}
void Model::set_yield(std::function<bool()>) {}
void Model::set_images(std::vector<Image>) {}
void Model::settle_idle(const std::atomic<bool>&) {}
void Model::begin_request() {}
void Model::save_profile() const {}
}  // namespace strata::ds4

namespace {
struct Seen {
    std::vector<std::string> errors, done;   // the ERR and DONE lines, in order
    int code = 0;                            // the program's exit code, or minus the signal that ended it
};

// Runs the program with `requests` requests at once and then the first prompt again, and reads until it ends.
Seen serve(int parallel, int requests, const std::string& error) {
    int in[2], out[2];
    if (pipe(in) != 0 || pipe(out) != 0) std::abort();
    const pid_t child = fork();
    if (child == 0) {
        dup2(in[0], 0);
        dup2(out[1], 1);
        for (const int fd : {in[0], in[1], out[0], out[1]}) close(fd);
        alarm(30);   // (a hang ends here, not with the build)
        g_requests = requests;
        g_error = error;
        std::vector<std::string> args = {"strata-dsv41", "--serve", "--pack", "none", "--max-context", "4096", "--eos", "1", "--parallel",
                                         std::to_string(parallel)};
        std::vector<char*> argv;
        for (std::string& a : args) argv.push_back(a.data());
        std::exit(ds4_main((int) argv.size(), argv.data()));
    }
    close(in[0]);
    close(out[1]);
    const auto send = [&](const std::string& text) {
        if (write(in[1], text.data(), text.size()) < 0) std::perror("write");   // (the program has ended: its exit code says why)
    };
    const auto request = [&](int id, const char* prompt) {
        return "GEN 64 temperature=0 " + (parallel > 1 ? "rid=" + std::to_string(id) + " " : "") + prompt + "\n";
    };
    Seen seen;
    int ended = 0;
    char line[4096];
    std::FILE* from = fdopen(out[0], "r");
    while (std::fgets(line, sizeof line, from) != nullptr) {
        const std::string l(line, std::strcspn(line, "\n"));
        const bool err = l.rfind("ERR", 0) == 0, done = l.rfind("DONE", 0) == 0;
        if (l.rfind("READY", 0) == 0) send(request(1, "10,11,12,13") + (requests > 1 ? request(2, "20,21,22,23,24") : ""));
        if (err) seen.errors.push_back(l);
        if (done) seen.done.push_back(l);
        // (with one conversation a request that fails ends on its ERR line, with several a DONE line follows it)
        if (!done && !(err && parallel == 1)) continue;
        if (++ended == requests) send(request(3, "10,11,12,13"));
        if (ended == requests + 1) send("QUIT\n");
    }
    std::fclose(from);
    close(in[1]);
    int status = 0;
    waitpid(child, &status, 0);
    seen.code = WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status);
    return seen;
}
}  // namespace

int main() {
    std::signal(SIGPIPE, SIG_IGN);
    const std::string read = "reads of the model's files that failed: 3", launch = "launch failure: GPU launches that did not run: 1";
    int failed = 0;
    for (const auto& [parallel, requests] : {std::pair{1, 1}, std::pair{2, 1}, std::pair{2, 2}}) {
        const auto check = [&, p = parallel, r = requests](bool ok, const char* what, const Seen& s) {
            if (ok) return;
            ++failed;
            std::fprintf(stderr, "FAIL: --parallel %d, %d requests, %s.  Exit code %d\n", p, r, what, s.code);
            for (const auto& lines : {s.errors, s.done})
                for (const std::string& l : lines) std::fprintf(stderr, "    %s\n", l.c_str());
        };
        // the last request got its 64 tokens after a prompt of 4, `reused` of them not read again
        const auto answered = [&, p = parallel](const Seen& s, int reused) {
            const std::string start = std::string("DONE ") + (p > 1 ? "3 " : "") + "64 4 ", end = " " + std::to_string(reused) + " 0 0";
            return !s.done.empty() && s.done.back().rfind(start, 0) == 0 && s.done.back().ends_with(end) && s.code == 0;
        };
        const Seen good = serve(parallel, requests, "");
        check(good.errors.empty() && answered(good, 3), "nothing fails: the prompt sent again is reused", good);

        std::vector<std::string> want;
        for (int id = 1; id <= requests; ++id) want.push_back("ERR " + (parallel > 1 ? std::to_string(id) + " " : "") + read);
        const Seen lost_read = serve(parallel, requests, read);
        check(lost_read.errors == want, "a failed read: every request ends with the error", lost_read);
        check(answered(lost_read, 0), "a failed read: the prompt sent again is read again", lost_read);

        const Seen lost_launch = serve(parallel, requests, launch);
        check(lost_launch.errors == std::vector<std::string>{"ERR fatal GPU error: " + launch} && lost_launch.done.empty() && lost_launch.code == 3,
              "a lost launch: the program ends", lost_launch);
    }
    if (failed == 0) std::puts("PASS: a failed step reaches the client as an error, with one conversation and with two");
    return failed == 0 ? 0 : 1;
}
