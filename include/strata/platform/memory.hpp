// include/strata/platform/memory.hpp - plan v0.3 P0.1/P1: keep a large host region resident.
//
// `cudaHostRegister` refuses the 31.6 GiB expert arena on Windows, and an unlocked arena is trimmed under memory
// pressure (the CPU pool then swung 2x between runs). With the n-gram table out of RAM there is headroom to lock
// it instead: raise the process's minimum working set by the region's size, then VirtualLock it (Windows needs
// only SeIncreaseWorkingSetPrivilege, which ordinary accounts hold). Linux: mlock.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace strata::platform {

struct LockResult {
    bool ok = false;
    uint64_t locked_bytes = 0;   ///< may be less than requested; the rest stays pageable
    std::string note;            ///< what was done or why it failed, for the startup print
};

/// Lock [p, p + bytes) into physical memory. Partial success is reported, not hidden.
LockResult lock_resident(void* p, uint64_t bytes);

/// Pin-by-need: lock several disjoint regions (the holes between the registered ranges of an arena).  The Windows
/// working-set minimum is raised ONCE for the total (lock_resident per region would add its margin every time);
/// stops at the first refusal and reports the bytes locked so far.  Undo each region with unlock_resident.
LockResult lock_resident_ranges(const std::vector<std::pair<void*, uint64_t>>& regions);

/// Undo lock_resident for the same region (best effort).
void unlock_resident(void* p, uint64_t bytes);

/// Fast bulk load (Windows): read [file_off, file_off + bytes) of `path` into `dst` with unbuffered overlapped reads
/// (FILE_FLAG_NO_BUFFERING, one completion port, `threads` threads keeping `qd` requests of `chunk` bytes in flight).
/// `file_off`, `dst`, `bytes` and `chunk` must be 4 KiB multiples; the window may run past the end of the file (the
/// tail is left as it was) - only the bytes before `file_off + need` must arrive.  The file must not be mapped by this
/// process meanwhile (NTFS serializes unbuffered reads of a mapped file).  0 for `chunk`/`qd`/`threads` = the defaults
/// (8 MiB, 32, 8; STRATA_LOAD_CHUNK_MIB / STRATA_LOAD_QD / STRATA_LOAD_THREADS).  False elsewhere than Windows.
bool read_unbuffered(const std::string& path, uint64_t file_off, void* dst, uint64_t bytes, uint64_t need,
                     std::string& err, uint64_t chunk = 0, int qd = 0, int threads = 0);

/// Anonymous memory for a resident copy of a file region (Windows): large pages when SeLockMemoryPrivilege can be
/// enabled (never pageable, no VirtualLock needed; STRATA_NO_LARGEPAGES skips them), else 4 KiB pages.  `large` says
/// which; `bytes` is rounded up to what was allocated.  nullptr when even the 4 KiB allocation failed (commit limit).
/// The large pages come with a deadline (alloc_large_pages): on a desktop whose RAM is a full standby list the OS must
/// evict and compact it into 2 MiB runs first (measured: 19 GiB in 9.3 s after 75 GiB of cached reads, 0.00 s otherwise).
/// `large_bytes`: the leading bytes in large pages (all, none, or a prefix when the deadline passed: the rest is 4 KiB pages
/// the caller must lock).
void* alloc_resident(uint64_t& bytes, uint64_t& large_bytes, std::string& note);
void free_resident(void* p);

/// Large pages (Windows) for `bytes` (a multiple of GetLargePageMinimum), given up after `deadline_ms`: one virtual range
/// (a VirtualAlloc2 placeholder) filled with large-page pieces of `piece` bytes one after another; when the deadline
/// passes or a piece is refused, every piece is freed again and nullptr comes back (the overshoot is at most one piece).
/// Without VirtualAlloc2 (before Windows 10 1803) one VirtualAlloc of the whole size, no deadline.  `note` says what
/// happened.  Free with free_large_pages (or free_resident, which knows the blocks this made).  deadline_ms < 0 = none;
/// STRATA_LARGEPAGE_WAIT_MS overrides it (callers pass their default).
/// `large_bytes` non-null: on the deadline keep the pieces got so far and fill the rest with 4 KiB pages; *large_bytes =
/// the large-page prefix.
void* alloc_large_pages(uint64_t bytes, int deadline_ms, std::string& note, uint64_t piece = 256ull << 20,
                        uint64_t* large_bytes = nullptr);
void free_large_pages(void* p);
/// Whether `bytes` of large pages can be had within `deadline_ms` (alloc_large_pages, then freed at once): for a caller that
/// needs ONE allocation (the expert arena's cudaHostRegister) - the probe makes the OS free the 2 MiB runs, the caller's own
/// VirtualAlloc(MEM_LARGE_PAGES) right after takes them; false = take 4 KiB pages instead of waiting minutes.
bool large_pages_ready(uint64_t bytes, int deadline_ms, std::string& note);
/// ONE VirtualAlloc(MEM_LARGE_PAGES) of `bytes` (a multiple of the minimum) on a helper thread, waited for at most
/// `deadline_ms` (< 0: no limit; STRATA_LARGEPAGE_WAIT_MS overrides).  nullptr on refusal or timeout (`note` says which);
/// a block that arrives after the timeout is freed by the helper.  For the expert arena, which must be one allocation.
void* alloc_large_pages_single(uint64_t bytes, int deadline_ms, std::string& note);

/// #243, Windows: the GPU's shared (non-local) memory budget and this process's use of it, from DXGI
/// (IDXGIAdapter3::QueryVideoMemoryInfo, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL) for the adapter whose LUID is the
/// 8 bytes at `luid` (cudaDeviceProp::luid).  Page-locked host memory the GPU maps is charged there.  False (and
/// `why` says so) when the query is not possible - always elsewhere than Windows.
bool gpu_shared_memory_budget(const void* luid, uint64_t& budget, uint64_t& usage, std::string& why);

/// The machine's physical RAM in bytes (0 when unknown).
uint64_t total_physical_memory();

/// The fork's auto low-RAM rule (generate.cpp; setup.py's NVFP4_ALL_RAM_GB is the same number): on below 92 GiB
/// installed (total_physical_memory), so a 96 GB PC (93.4-95.6 GiB listed) keeps every expert in RAM and a 64 GB one
/// does not.  Measured with 88 GiB left to the engine (ram88): the arena 13.1 ms a round, 21 GiB free; low-RAM 20.3.
constexpr uint64_t kLowRamBelowGib = 92;
/// 0.1.42-nvfp4.2: from 92 GiB on, a pack whose experts (experts.bin) do not fit with kLowRamBesideGib more is low-RAM
/// too - the all-Q8_0 pack (119.5 GiB) on a 128 GB PC (127.2 GiB listed).  16 = what the engine, the server and the
/// image encoder took beside the experts (4.5-5.7 GiB, the GPTQ and mix packs) + 10 for Windows and the desktop.
/// The NVFP4+Q8 mix (103.1 GiB) keeps the arena there: 107 GiB more in use, ~10 still available beside the desktop.
constexpr uint64_t kLowRamBesideGib = 16;
/// The RAM the low-RAM mode leaves free when the pack's size turned it on (generate.cpp; below 92 GiB it is 6): with
/// 6 the Q8_0 pack left the 128 GB desktop too little (a background job was killed), with 10 it ran (46-47 tok/s).
constexpr uint64_t kLowRamBySizeHeadroomGib = 10;
inline bool low_ram_auto(uint64_t installed, uint64_t experts = 0) {
    return installed > 0 && (installed < (kLowRamBelowGib << 30) || installed < experts + (kLowRamBesideGib << 30));
}
/// low_ram_auto because of the pack's size, not because of a PC below 92 GiB
inline bool low_ram_by_size(uint64_t installed, uint64_t experts) {
    return installed >= (kLowRamBelowGib << 30) && low_ram_auto(installed, experts);
}

/// Windows' page files.  The commit limit is RAM + page files, and under WDDM the GPU's allocations are charged to it
/// too (~30 GiB on a 32 GB card): the NVFP4 models commit ~100 GiB.  Sizes in Windows' dialog units ("MB" = MiB), so
/// a file typed as 64000 counts 64000.  Only what is there for sure counts: a page file Windows grows on demand
/// (system-managed, or an initial size below the maximum) may not grow in time while WDDM charges the VRAM (upstream
/// issue #60: "System managed" and 4096-32768 MB still failed, a fixed 64 GB worked).  Below kPageFileWarnMb in all,
/// the engine and setup warn; kPageFileAdviseMb is what they advise, as a fixed size (initial = maximum): 65536, the
/// size setup's page_file_advice advises since upstream 0.1.42 (#1693, PAGE_FILE_FIXED_MB).
constexpr uint64_t kPageFileWarnMb = 60000, kPageFileAdviseMb = 65536;

/// One PagingFiles entry ("C:\pagefile.sys 16000 64000", "C:\pagefile.sys 0 0" or "?:\pagefile.sys"): the drive
/// ('?' = every drive automatic) and its sizes, -1 when Windows manages the size.  False for an empty line.
inline bool parse_paging_file(const std::string& line, char& drive, int64_t& initial_mb, int64_t& max_mb) {
    size_t a = line.find_first_not_of(' ');
    if (a == std::string::npos || line.size() < a + 2 || line[a + 1] != ':') return false;
    drive = line[a] >= 'a' && line[a] <= 'z' ? (char) (line[a] - 'a' + 'A') : line[a];
    initial_mb = max_mb = -1;
    const size_t sp = line.find(' ', a);
    if (sp != std::string::npos) {
        long long i = -1, m = -1;
        if (std::sscanf(line.c_str() + sp, "%lld %lld", &i, &m) == 2 && m > 0) {
            initial_mb = i;
            max_mb = m;
        }
    }
    return true;
}

/// What one page file has for sure (MB): its size now, or its configured initial size when that is larger (a size
/// raised in the dialog), the initial size no more than the file is now plus the volume's free space.  Never the
/// maximum, nor what a system-managed file (`initial_mb` -1) may grow to.
inline uint64_t page_file_guaranteed_mb(int64_t initial_mb, uint64_t free_mb, uint64_t current_mb) {
    uint64_t want = initial_mb > 0 ? (uint64_t) initial_mb : 0;
    if (want > current_mb + free_mb) want = current_mb + free_mb;
    return want > current_mb ? want : current_mb;
}

/// Whether Windows grows a page file on demand: system-managed (`max_mb` -1), or an initial size below the maximum.
inline bool page_file_grows(int64_t initial_mb, int64_t max_mb) { return max_mb <= 0 || initial_mb < max_mb; }

/// The configured page files (HKLM\...\Memory Management\PagingFiles, what the Virtual memory dialog writes), each
/// counted by page_file_guaranteed_mb.  `known` false off Windows or when the setting cannot be read.
struct PageFiles {
    bool known = false;
    uint64_t total_mb = 0;   ///< what they have for sure, every drive summed
    bool grows = false;      ///< one of them is set to grow on demand (page_file_grows)
    std::string detail;      ///< "C: 64000 MB, D: system-managed, now 6000 MB", for the log
};
PageFiles page_files();

/// #357/#577: whether the OS file cache could keep the `read_bytes` the expert files are read for, beside
/// `arena_bytes` of RAM held by the engine's own copy of the experts and `margin` for everything else, with `avail`
/// bytes of RAM available.  The file tier passes only the expert bytes it really reads from the files (the experts
/// outside its resident RAM copy) and the RAM that copy really holds - not every shard's bytes and the requested
/// budget, which on a 96 GB PC (#577) made the file tier read unbuffered when the cache could keep its reads.
/// #1194: the file tier's reads are a skewed set (the GPU cache and the RAM copy took the hottest experts; the same
/// few of the rest come back token after token), so the cache does not have to hold all `read_bytes` to serve most of
/// them.  With `hot_fraction` < 1 it is enough that the room holds that share of them, but never less than
/// `floor_bytes` (below it the cache holds nothing worth having) and never more than every read.  The defaults ask for
/// every byte, as the Windows rule does.  Measured on Linux (#1194, a Tesla P100 box under 20 to 32 GB cgroups): through
/// the cache beat the unbuffered reads at every room tried, down to 7% of the read bytes (decode +7% to +118%, a third to
/// a sixth of the drive traffic).
inline bool file_cache_keeps(uint64_t avail, uint64_t arena_bytes, uint64_t read_bytes,
                             uint64_t margin = 4ull << 30, double hot_fraction = 1.0, uint64_t floor_bytes = 0) {
    const uint64_t room = avail > arena_bytes + margin ? avail - arena_bytes - margin : 0;
    uint64_t need = (uint64_t) ((double) read_bytes * hot_fraction);
    if (need < floor_bytes) need = floor_bytes;
    if (need > read_bytes) need = read_bytes;
    return room >= need;
}

/// #3237: with the room rule saying the file cache could keep the experts that come back, but holding only
/// `held_fraction` (< 0.5) of the read set: whether the unbuffered reads win, from a start-up timing of the drive both
/// ways (`direct_bps`: O_DIRECT preads on the I/O threads, `cached_bps`: first touches of a mapping's pages).
/// On a PCIe 5 NVMe (8.2 GB/s direct against 4.9 through the cache, the cache holding 13%) the cached path read prompts at
/// half the speed and decoded 3-4x slower than unbuffered reads (#3237).  On a 1.7-2.5 GB/s NVMe (ext4, notes-021-iD) the
/// cache decoded 1.1-1.6x faster at 10-60% held while direct reads read prompts 1.1-1.4x faster, so a timing ratio alone
/// (2.0x there, 1.66x on the reporter's) cannot separate the two: a miss costs 1/bandwidth, and only on a fast drive is
/// a miss cheap enough that the cache's faults and read-ahead cost more than the hits save.  Hence an absolute floor: the
/// direct path must run at 4 GB/s or more.  Then a cache that holds under 30% needs the direct path 1.3x faster; up to
/// half, 1.5x.
inline bool file_tier_prefers_direct(double held_fraction, double direct_bps, double cached_bps) {
    if (!(direct_bps > 0.0) || !(cached_bps > 0.0)) return false;
    if (held_fraction >= 0.5 || direct_bps < 4.0e9) return false;
    const double ratio = direct_bps / cached_bps;
    return held_fraction < 0.3 ? ratio >= 1.3 : ratio >= 1.5;
}

/// Whether `advise_willneed` asks the OS for anything: not on Windows, nor with STRATA_READ_AHEAD=0.
bool read_ahead_enabled();
/// Asks the OS to start reading [p, p + bytes) of a file mapping, without waiting.  Linux reads at most one
/// readahead window per request, so the range is asked for in 128 KiB steps.
void advise_willneed(const void* p, uint64_t bytes);
/// The same for [offset, offset + bytes) of an open file.
void advise_willneed(int fd, uint64_t offset, uint64_t bytes);

/// What the OS says this process read from storage: `read_bytes` (/proc/self/io: bytes fetched from the block layer on
/// its behalf, page faults on a mapping included, page-cache hits not) and `major_faults` (/proc/self/stat).  Linux
/// only; `valid` is false elsewhere.  Take one at the start of a request and one at its end.
struct ProcIo {
    bool valid = false;
    uint64_t read_bytes = 0, major_faults = 0;
};
ProcIo proc_io_sample();

}  // namespace strata::platform
