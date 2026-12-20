// Node 用の計測入口: 1 文ずつ合成して WAV と時間を書く。
//   node bench.js MODEL.gguf VOICE.gguf|none PRECISION THREADS TEXTS.txt OUTDIR
// seed は文番号 (irodori-cpu の bench_local/cpu_bench.py と同じ)。

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "gguf.h"
#include "kernels.h"
#include "options.h"
#include "synthesizer.h"
#include "wav.h"

using namespace irodori;

int main(int argc, char ** argv) {
    if (argc < 7) {
        std::fprintf(stderr, "usage: bench MODEL VOICE|none PRECISION THREADS TEXTS OUTDIR\n");
        return 2;
    }
    try {
        const std::string model_path = argv[1], voice_path = argv[2], texts_path = argv[5], outdir = argv[6];
        set_threads(std::stoi(argv[4]));
        const char * why = nullptr;
        std::string prec = argv[3];
        if (prec == "int8-exact") {
            setenv("IRODORI_WASM_EXACT", "1", 1);
            prec = "int8";
        }
        const Precisions precisions = parse_precisions(prec);
        const Kernels kernels = kernels_at(select_kernels(precisions, &why), precisions.dit, precisions.attention);
        std::fprintf(stderr, "kernels: %s (%s), %s, %d threads\n", kernels.name, why, precision_name(kernels.precision), threads());
        const auto t0 = std::chrono::steady_clock::now();
        const Gguf model(model_path);
        Synthesizer synth(model, kernels, precisions);
        const Options options(model, synth);
        const Voice voice = voice_path == "none" ? Voice{} : synth.load_voice(voice_path);
        const double load = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::ifstream in(texts_path);
        std::string line;
        double audio = 0, took = 0;
        int n = 0;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            const auto s0 = std::chrono::steady_clock::now();
            // IRODORI_CODEC_DECODER chooses the codec's decoder (original, w768-48k or w384-48k in a PDD file).
            Values values;
            if (const char * d = std::getenv("IRODORI_CODEC_DECODER"); d && *d) values["codec_decoder"] = std::string(d);
            const Request r = options.request(line, values, (uint64_t) n);
            Request rr = r;
            rr.seed = (uint64_t) n;
            const Synthesizer::Result res = synth.synthesize(rr, voice);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
            char name[64];
            std::snprintf(name, sizeof name, "/%02d.wav", n);
            write_wav(outdir + name, res.samples, synth.sample_rate());
            const double dur = (double) res.samples.size() / synth.sample_rate();
            audio += dur;
            took += sec;
            std::printf("{\"n\":%d,\"seconds\":%.2f,\"took\":%.3f,\"text\":%.3f,\"sampling\":%.3f,\"codec\":%.3f}\n", n, dur, sec,
                        res.text_seconds, res.sampling_seconds, res.codec_seconds);
            std::fflush(stdout);
            n++;
        }
        std::printf("{\"sentences\":%d,\"audio\":%.1f,\"synthesis\":%.2f,\"rtfx\":%.3f,\"load\":%.2f}\n", n, audio, took, audio / took, load);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
