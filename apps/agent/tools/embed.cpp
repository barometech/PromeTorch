// Вшивает файлы интерфейса в программу: из web/* делает web_assets.cpp с массивами байтов.
//   pa_embed <выход.cpp> <файл>...
// Отдельная маленькая программа, чтобы сборке не нужен был ни Python, ни другой интерпретатор.
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "pa_embed <out.cpp> <file>...\n");
        return 64;
    }
    std::string out = "// Создано pa_embed из web/ — не править руками.\n#include \"server.h\"\n\nnamespace pa {\nnamespace {\n";
    std::vector<std::string> names;
    std::vector<size_t> sizes;
    for (int i = 2; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "pa_embed: не открыть %s\n", argv[i]);
            return 66;
        }
        std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::string name = argv[i];
        size_t slash = name.find_last_of("/\\");
        if (slash != std::string::npos) name = name.substr(slash + 1);
        out += "const unsigned char kData" + std::to_string(names.size()) + "[] = {";
        char buf[8];
        for (size_t k = 0; k < data.size(); ++k) {
            if (k % 24 == 0) out += "\n";
            std::snprintf(buf, sizeof(buf), "%u,", static_cast<unsigned>(static_cast<unsigned char>(data[k])));
            out += buf;
        }
        out += "0};\n";
        names.push_back(name);
        sizes.push_back(data.size());
    }
    out += "const WebAsset kAssets[] = {\n";
    for (size_t i = 0; i < names.size(); ++i)
        out += "    {\"" + names[i] + "\", kData" + std::to_string(i) + ", " + std::to_string(sizes[i]) + "},\n";
    out += "};\n}  // namespace\n\nconst WebAsset* web_assets(size_t& count) {\n    count = sizeof(kAssets) / sizeof(kAssets[0]);\n    return kAssets;\n}\n\n}  // namespace pa\n";
    // Не трогаем файл, если содержимое то же: иначе каждая сборка пересобирала бы его зря.
    {
        std::ifstream old(argv[1], std::ios::binary);
        if (old) {
            std::string cur((std::istreambuf_iterator<char>(old)), std::istreambuf_iterator<char>());
            if (cur == out) return 0;
        }
    }
    std::ofstream o(argv[1], std::ios::binary);
    if (!o) {
        std::fprintf(stderr, "pa_embed: не записать %s\n", argv[1]);
        return 73;
    }
    o << out;
    return 0;
}
