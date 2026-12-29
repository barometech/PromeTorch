#pragma once
// Терминальный интерфейс: диалог с агентом в обычном терминале.

#include <string>

#include "agent.h"

namespace pa {

// Запускает диалог. initial_prompt — первый запрос, если он задан в командной строке.
int run_tui(Agent& agent, const std::string& initial_prompt);

}  // namespace pa
