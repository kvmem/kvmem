#include "kvmem/prefix_checkpoint.hpp"
#include <iostream>
#include <memory>
#include <stdexcept>

using namespace kvmem;
static void check(bool value) { if (!value) throw std::runtime_error("prefix checkpoint contract failed"); }
struct Record {
    uint64_t row = 0;
    CheckpointPurpose purposes = CheckpointPurpose::Endpoint;
    std::shared_ptr<int> state;
    uint64_t size = 8;
    CheckpointInfo checkpoint_info() const { return {row, purposes, state.get(), size}; }
};
int main() {
    // A missing state does not discard the observed equal prefix. The next
    // request must recover after one cold reconstruction, including pressure.
    CheckpointCatalog<Record> catalog({4, 32});
    catalog.remember({3465, CheckpointPurpose::QueryReplay, std::make_shared<int>(1)});
    check(!catalog.select(prefix_restore_limit(3464, 3550, 3800, true), [](const auto&) { return true; }));
    const auto learned = prefix_anchor(0, 3464, 3465);
    catalog.remember({learned, CheckpointPurpose::ReuseAnchor, std::make_shared<int>(2)});
    for (uint64_t row = 3500; row < 3512; ++row)
        catalog.remember({row, CheckpointPurpose::Endpoint, std::make_shared<int>(3)});
    const auto base = catalog.select(3464, [](const auto&) { return true; });
    check(base && base->row == 3464 && catalog.size() == 4 && catalog.bytes() == 32);
    check(!catalog.select(3464, [](const auto&) { return false; }));

    // Equal-boundary roles share one state. Rewind invalidates all later marks;
    // external active-request leases survive catalog eviction and cancellation.
    auto lease = base->state;
    catalog.truncate(3464);
    catalog.remember({3464, CheckpointPurpose::QueryReplay, lease});
    check(catalog.size() == 1 && catalog.bytes() == 8);
    check(has_purpose(catalog.front().purposes, CheckpointPurpose::ReuseAnchor));
    catalog.clear();
    check(*lease == 2);

    // Native groups are indivisible; exact endpoints remain legal. Ordinary
    // decoding leaves a row for logits and an empty input never underflows.
    check(prefix_anchor(0, 150, 300, {{100, 200}}) == 100);
    check(prefix_anchor(0, 200, 300, {{100, 200}}) == 200);
    check(prefix_restore_limit(100, 100, 100, true) == 99);
    check(prefix_restore_limit(0, 0, 0, true) == 0);
    check(prefix_anchor(200, 200, 400) == 200);
    CheckpointCatalog<Record> native_slots({3, 32});
    native_slots.slot(CheckpointPurpose::QueryReplay) = {200, CheckpointPurpose::QueryReplay, std::make_shared<int>(5)};
    native_slots.slot(CheckpointPurpose::Endpoint) = {200, CheckpointPurpose::Endpoint, std::make_shared<int>(6)};
    const auto prefer_endpoint = [](const Record & a, const Record &) {
        return has_purpose(a.purposes, CheckpointPurpose::Endpoint);
    };
    check(*native_slots.select(200, [](const auto&) { return true; }, prefer_endpoint)->state == 6);
    check(*native_slots.select(200, [](const auto & r) { return *r.state == 5; }, prefer_endpoint)->state == 5);
    catalog.remember({10, CheckpointPurpose::ReuseAnchor, std::make_shared<int>(4), 64});
    check(catalog.empty());

    // Regression: under CheckpointLimits{3}, an inherited/old QueryReplay plus a
    // new ReuseAnchor and new QueryReplay must never permanently starve Endpoint
    // checkpoints across subsequent continuation turns.
    {
        CheckpointCatalog<Record> poly({3});
        poly.remember({70000, CheckpointPurpose::QueryReplay, std::make_shared<int>(10)});
        poly.remember({71000, CheckpointPurpose::ReuseAnchor, std::make_shared<int>(11)});
        poly.remember({72552, CheckpointPurpose::QueryReplay, std::make_shared<int>(12)});
        check(poly.size() == 3);
        check(!has_purpose(poly.front().purposes, CheckpointPurpose::QueryReplay));
        check(has_purpose(poly.back().purposes, CheckpointPurpose::QueryReplay));
        for (uint64_t row : {76122ULL, 84198ULL, 91627ULL, 99636ULL, 102352ULL}) {
            check(poly.would_retain(row, CheckpointPurpose::Endpoint));
            poly.remember({row, CheckpointPurpose::Endpoint, std::make_shared<int>(int(row))});
            check(poly.size() == 3);
            check(poly.back().row == row);
            const auto hit = poly.select(row, [](const auto&) { return true; });
            check(hit && hit->row == row);
            const auto anchor = poly.select(71000, [](const auto&) { return true; });
            check(anchor && anchor->row == 71000);
        }
        // Demoting a completed QueryReplay lets newer Endpoints advance into the
        // middle slot as well, while keeping ReuseAnchor intact.
        poly.clear_purpose(CheckpointPurpose::QueryReplay);
        poly.remember({105000, CheckpointPurpose::Endpoint, std::make_shared<int>(105000)});
        check(poly.size() == 3);
        check(poly.select(71000, [](const auto&) { return true; })->row == 71000);
        check(poly.select(103000, [](const auto&) { return true; })->row == 102352);
        check(poly.select(108000, [](const auto&) { return true; })->row == 105000);
    }

    // Regression: multiple high-priority marks (ReuseAnchor + MediaBoundary +
    // QueryReplay or multiple MediaBoundary marks) must not starve the newest
    // Endpoint in a multi-slot catalog, and same-frontier merges must preserve
    // non-QueryReplay bits when QueryReplay is cleared.
    {
        CheckpointCatalog<Record> media({3});
        auto shared_boundary = std::make_shared<int>(200);
        media.remember({100, CheckpointPurpose::ReuseAnchor, std::make_shared<int>(100)});
        media.remember({200, CheckpointPurpose::MediaBoundary, shared_boundary});
        media.remember({200, CheckpointPurpose::QueryReplay, shared_boundary});
        check(media.size() == 2);
        check(has_purpose(media.back().purposes, CheckpointPurpose::MediaBoundary));
        check(has_purpose(media.back().purposes, CheckpointPurpose::QueryReplay));
        // A later QueryReplay clears only the old QueryReplay bit, never MediaBoundary.
        media.remember({300, CheckpointPurpose::QueryReplay, std::make_shared<int>(300)});
        check(media.size() == 3);
        const auto mb = media.select(200, [](const auto&) { return true; });
        check(mb && mb->row == 200 && has_purpose(mb->purposes, CheckpointPurpose::MediaBoundary));
        check(!has_purpose(mb->purposes, CheckpointPurpose::QueryReplay));
        // Latest Endpoint still survives alongside ReuseAnchor and the newer tier-2 mark.
        check(media.would_retain(400, CheckpointPurpose::Endpoint));
        media.remember({400, CheckpointPurpose::Endpoint, std::make_shared<int>(400)});
        check(media.size() == 3 && media.back().row == 400);
        check(media.select(100, [](const auto&) { return true; })->row == 100);
        check(media.select(400, [](const auto&) { return true; })->row == 400);
        // Multiple MediaBoundary marks also never starve the latest Endpoint.
        CheckpointCatalog<Record> two_images({3});
        two_images.remember({100, CheckpointPurpose::ReuseAnchor, std::make_shared<int>(100)});
        two_images.remember({200, CheckpointPurpose::MediaBoundary, std::make_shared<int>(200)});
        two_images.remember({300, CheckpointPurpose::MediaBoundary, std::make_shared<int>(300)});
        check(two_images.would_retain(400, CheckpointPurpose::Endpoint));
        two_images.remember({400, CheckpointPurpose::Endpoint, std::make_shared<int>(400)});
        check(two_images.size() == 3 && two_images.back().row == 400);
        check(two_images.select(100, [](const auto&) { return true; })->row == 100);
        check(two_images.select(300, [](const auto&) { return true; })->row == 300);
        // Clearing a finished QueryReplay lets MediaBoundary + ReuseAnchor + Endpoint all coexist.
        CheckpointCatalog<Record> post_replay({3});
        auto anchor_lease = std::make_shared<int>(150);
        post_replay.remember({150, CheckpointPurpose::ReuseAnchor, anchor_lease});
        post_replay.remember({150, CheckpointPurpose::QueryReplay, anchor_lease});
        post_replay.remember({250, CheckpointPurpose::MediaBoundary, std::make_shared<int>(250)});
        post_replay.remember({350, CheckpointPurpose::QueryReplay, std::make_shared<int>(350)});
        post_replay.clear_purpose(CheckpointPurpose::QueryReplay);
        post_replay.remember({450, CheckpointPurpose::Endpoint, std::make_shared<int>(450)});
        check(post_replay.size() == 3);
        const auto kept_anchor = post_replay.select(150, [](const auto&) { return true; });
        check(kept_anchor && kept_anchor->row == 150 &&
              has_purpose(kept_anchor->purposes, CheckpointPurpose::ReuseAnchor) &&
              !has_purpose(kept_anchor->purposes, CheckpointPurpose::QueryReplay));
        check(post_replay.select(250, [](const auto&) { return true; })->row == 250);
        check(post_replay.select(450, [](const auto&) { return true; })->row == 450);
        check(*anchor_lease == 150);
    }

    // Single-slot retention (limits.count == 1) preserves strict purpose priority
    // so reclaim checks never let an optional Endpoint displace ReuseAnchor or MediaBoundary.
    {
        int a = 1, b = 2;
        const auto keep_anchor = retain_checkpoints(
            {{100, CheckpointPurpose::ReuseAnchor, &a, 8}, {200, CheckpointPurpose::Endpoint, &b, 8}},
            CheckpointLimits{1});
        check(keep_anchor.size() == 1 && keep_anchor.front() == 0);
        const auto keep_media = retain_checkpoints(
            {{100, CheckpointPurpose::MediaBoundary, &a, 8}, {200, CheckpointPurpose::Endpoint, &b, 8}},
            CheckpointLimits{1});
        check(keep_media.size() == 1 && keep_media.front() == 0);
        const auto displace_demoted = retain_checkpoints(
            {{100, CheckpointPurpose::None, &a, 8}, {200, CheckpointPurpose::Endpoint, &b, 8}},
            CheckpointLimits{1});
        check(displace_demoted.size() == 1 && displace_demoted.front() == 1);
        CheckpointCatalog<Record> single({1});
        single.remember({100, CheckpointPurpose::ReuseAnchor, std::make_shared<int>(1)});
        check(!single.would_retain(200, CheckpointPurpose::Endpoint));
        check(single.would_retain(200, CheckpointPurpose::ReuseAnchor));
    }

    // Rolling PrefillProgress checkpoints: replace older PrefillProgress marks
    // in place, never evict existing Endpoints/ReuseAnchor when updating, and
    // auto-clean when superseded by QueryReplay or Endpoint without disturbing
    // demoted (None) checkpoints.
    {
        CheckpointCatalog<Record> rolling({5, 40});
        rolling.remember({100, CheckpointPurpose::ReuseAnchor, std::make_shared<int>(100), 8});
        rolling.remember({200, CheckpointPurpose::Endpoint, std::make_shared<int>(200), 8});
        rolling.remember({300, CheckpointPurpose::Endpoint, std::make_shared<int>(300), 8});
        rolling.remember({400, CheckpointPurpose::QueryReplay, std::make_shared<int>(400), 8});
        rolling.clear_purpose(CheckpointPurpose::QueryReplay); // demoted -> None

        auto p1 = std::make_shared<int>(1000);
        std::weak_ptr<int> weak_p1 = p1;
        check(rolling.would_retain(1000, CheckpointPurpose::PrefillProgress, 8));
        rolling.remember({1000, CheckpointPurpose::PrefillProgress, std::move(p1), 8});
        check(rolling.size() == 5 && rolling.bytes() == 40 && rolling.back().row == 1000);

        // Next rolling PrefillProgress fits the exact 5-slot / 40-byte budget by
        // replacing p1 in place without evicting any existing mark.
        auto p2 = std::make_shared<int>(2000);
        std::weak_ptr<int> weak_p2 = p2;
        check(rolling.would_retain(2000, CheckpointPurpose::PrefillProgress, 8));
        rolling.remember({2000, CheckpointPurpose::PrefillProgress, std::move(p2), 8});
        check(weak_p1.expired());
        check(rolling.size() == 5 && rolling.bytes() == 40 && rolling.back().row == 2000);
        check(rolling.select(100, [](const auto&) { return true; })->row == 100);
        check(rolling.select(200, [](const auto&) { return true; })->row == 200);
        check(rolling.select(300, [](const auto&) { return true; })->row == 300);
        check(rolling.select(400, [](const auto&) { return true; })->row == 400);

        // Remembering Endpoint at a newer frontier removes PrefillProgress@2000
        // while keeping demoted QueryReplay@400 intact.
        check(rolling.would_retain(2500, CheckpointPurpose::Endpoint, 8));
        rolling.remember({2500, CheckpointPurpose::Endpoint, std::make_shared<int>(2500), 8});
        check(weak_p2.expired());
        check(rolling.size() == 5 && rolling.bytes() == 40 && rolling.back().row == 2500);
        check(rolling.select(400, [](const auto&) { return true; })->row == 400);
        check(rolling.select(2000, [](const auto&) { return true; })->row == 400);

        // Same-frontier merge upgrades PrefillProgress to ReuseAnchor and never
        // downgrades Endpoint into PrefillProgress.
        CheckpointCatalog<Record> upgrade({3});
        upgrade.remember({500, CheckpointPurpose::PrefillProgress, std::make_shared<int>(500), 8});
        upgrade.remember({500, CheckpointPurpose::ReuseAnchor, std::make_shared<int>(501), 8});
        check(upgrade.size() == 1 &&
              has_purpose(upgrade.front().purposes, CheckpointPurpose::ReuseAnchor) &&
              !has_purpose(upgrade.front().purposes, CheckpointPurpose::PrefillProgress));
        upgrade.remember({600, CheckpointPurpose::Endpoint, std::make_shared<int>(600), 8});
        upgrade.remember({600, CheckpointPurpose::PrefillProgress, std::make_shared<int>(601), 8});
        check(upgrade.size() == 2 &&
              has_purpose(upgrade.back().purposes, CheckpointPurpose::Endpoint) &&
              !has_purpose(upgrade.back().purposes, CheckpointPurpose::PrefillProgress));
    }

    std::cout << "prefix checkpoint: reconstruction, retention, leases and boundaries passed\n";
}
