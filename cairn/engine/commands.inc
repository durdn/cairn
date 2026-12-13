// Called on the serve thread between requests, after all pending reads.
// An OPEN owns this process until QUIT. An edited prefix must never match
// an ordinary GEN request or be published to a conversation cache.
if (cairn_revision >= 0 || line == "CAIRN") {
    const auto reject = [](const char* why) {
        std::printf("ERR CAIRN %s\n", why);
        std::fflush(stdout);
        return Flow::next;
    };
    if (line == "QUIT") return Flow::quit;
    if (asleep || batch_on() || bs.size() > 1 || o.batch > 1 || o.prompt_cache < 1 ||
        o.spec > 1 || o.suffix_draft || o.vision || o.kv_resident || o.conversation_cache_mib ||
        o.conversation_cache_disk_mib || disk.enabled() || !live_imgs.empty() ||
        (!bs.empty() && (bs[0].cached || bs[0].partial)))
        return reject("need a private target-only text slot without parking");
    auto& owner = slot_session(0);
    if (cairn_revision < 0) {
        if (!live.empty() || !checks.empty()) return reject("need a fresh process");
        const auto ready = owner.cairn_ready();
        if (!ready.ok()) return reject(ready.message.c_str());
        cairn_revision = 0;
        std::printf("CAIRN 0 0\n");
        std::fflush(stdout);
        return Flow::next;
    }
    std::istringstream input(line);
    std::string op;
    int64_t rev, size;
    if (!(input >> op >> rev >> size) || rev != cairn_revision || size != (int64_t) live.size() ||
        (size && !live_ok)) return reject("stale revision or extent");
    if (op == "ZAP") {
        basalt::model::cairn::Plan next;
        if (!basalt::model::cairn::plan(input, live, next)) return reject("bad ranges");
        ckd_finish();
        const auto before = owner.kv_bytes();
        const auto result = owner.cairn_move(next, size);
        if (!result.ok()) {
            reject(result.message.c_str());
            // A transfer failure may leave partial writes. Never resume.
            return result.status == basalt::model::Status::Refused ? Flow::next : Flow::error;
        }
        live.swap(next.ids);
        checks.clear();
        conversations->limit_reuse(0);
        cur.assign(live.begin(), live.end());
        owner.kv_trim((int64_t) live.size());
        std::printf("ZAPPED %lld %zu %lld %lld\n", (long long) ++cairn_revision,
                    live.size(), (long long) before, (long long) owner.kv_bytes());
        std::fflush(stdout);
        return Flow::next;
    }
    int cap;
    std::string suffix, extra;
    if (op != "APPEND" || !(input >> cap >> suffix) || cap <= 0 || (input >> extra) ||
        suffix.find_first_not_of("0123456789,") != std::string::npos)
        return reject("expected APPEND or ZAP");
    line = "GEN " + std::to_string(cap) + " seed=42 " + suffix;
}
