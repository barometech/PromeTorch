// ============================================================================
// test_think_split.cpp — ThinkSplit (promeserve/think_split.h): отделение
// <think>…</think> от ответа целиком и по любым кускам потока.
// ============================================================================
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "promeserve/think_split.h"

using promeserve::ThinkSplit;

namespace {
// поток по кускам заданной длины → склеенные thinking и content
std::pair<std::string, std::string> by_pieces(const std::string& text, size_t n) {
    ThinkSplit s;
    std::string th, co;
    for (size_t i = 0; i < text.size(); i += n) {
        auto r = s.feed(text.substr(i, n));
        th += r.first;
        co += r.second;
    }
    auto r = s.flush();
    return {th + r.first, co + r.second};
}
}  // namespace

TEST(ThinkSplit, SplitsThinkingFromAnswer) {
    const std::string t = "<think>\nПользователь спрашивает про роман.\n</think>\n\nРоман написал Лев Толстой.";
    auto r = ThinkSplit::split(t);
    EXPECT_EQ(r.first, "Пользователь спрашивает про роман.");
    EXPECT_EQ(r.second, "Роман написал Лев Толстой.");
    for (size_t n : {1, 2, 3, 5, 7, 8, 9, 13, 1000}) {
        auto p = by_pieces(t, n);
        EXPECT_EQ(p.first, r.first) << "pieces of " << n;
        EXPECT_EQ(p.second, r.second) << "pieces of " << n;
    }
}

TEST(ThinkSplit, NoThinkingPassesThrough) {
    for (const std::string& t : {std::string("Лев Толстой."), std::string("  <b>жирный</b>"), std::string("<thi"),
                                std::string("\n\nОтвет <think> внутри не считается")}) {
        auto r = ThinkSplit::split(t);
        EXPECT_EQ(r.first, "") << t;
        EXPECT_EQ(r.second, t) << t;
        for (size_t n : {1, 2, 3}) {
            auto p = by_pieces(t, n);
            EXPECT_EQ(p.first, "") << t << " / " << n;
            EXPECT_EQ(p.second, t) << t << " / " << n;
        }
    }
}

TEST(ThinkSplit, EmptyAndUnfinishedThinking) {
    auto r = ThinkSplit::split("<think>\n\n</think>\n\nОтвет.");   // think=false у Qwen3
    EXPECT_EQ(r.first, "");
    EXPECT_EQ(r.second, "Ответ.");
    r = ThinkSplit::split("<think>\nДумаю, думаю");   // оборвалось на размышлениях
    EXPECT_EQ(r.first, "Думаю, думаю");
    EXPECT_EQ(r.second, "");
    for (size_t n : {1, 4}) {
        auto p = by_pieces("<think>\nДумаю, думаю", n);
        EXPECT_EQ(p.first, "Думаю, думаю") << n;
        EXPECT_EQ(p.second, "") << n;
    }
    // «</» внутри размышлений, не тег
    r = ThinkSplit::split("<think>a </b> b</think>ok");
    EXPECT_EQ(r.first, "a </b> b");
    EXPECT_EQ(r.second, "ok");
    EXPECT_EQ(by_pieces("<think>a </b> b</think>ok", 1).first, "a </b> b");
}

TEST(ThinkSplit, StreamingDoesNotHoldBackPlainText) {
    // в размышлениях отдаётся всё, кроме возможного начала </think> и пробелов перед ним
    ThinkSplit s;
    auto a = s.feed("<think>раз два");
    EXPECT_EQ(a.first, "раз два");
    auto b = s.feed(" три </th");
    EXPECT_EQ(b.first, " три");
    auto c = s.feed("ink>\nответ");
    EXPECT_EQ(c.first, "");
    EXPECT_EQ(c.second, "ответ");
    auto d = s.feed(" дальше");
    EXPECT_EQ(d.second, " дальше");
}
