#pragma once

#include <windows.h>
#include <string>

namespace shu::startup {

constexpr wchar_t RUN_KEY[] = L"Software\\Microsoft\\Windows\\CurrentVersion\\Run";
constexpr wchar_t VALUE_NAME[] = L"ShuBeanCursorDesktop";
constexpr DWORD MAX_COMMAND = 260; // Windows Run value limit, including quotes and arguments.

struct State {
    std::wstring command;
    LSTATUS error = ERROR_SUCCESS;
    bool enabled = false;
};

// Read on demand so deleting the entry outside the app is respected.
inline State query() {
    State state;
    wchar_t path[MAX_COMMAND + 1];
    DWORD length = GetModuleFileNameW(nullptr, path, MAX_COMMAND + 1);
    if (!length) {
        state.error = GetLastError();
        return state;
    }
    state.command = L"\"" + std::wstring(path, length) + L"\" --startup";
    if (state.command.size() > MAX_COMMAND) {
        state.error = ERROR_FILENAME_EXCED_RANGE;
        return state;
    }

    wchar_t value[MAX_COMMAND + 1]{};
    DWORD bytes = sizeof(value);
    LSTATUS result = RegGetValueW(HKEY_CURRENT_USER, RUN_KEY, VALUE_NAME,
                                  RRF_RT_REG_SZ, nullptr, value, &bytes);
    if (result == ERROR_FILE_NOT_FOUND) return state;
    if (result != ERROR_SUCCESS) {
        state.error = result;
    } else if (bytes == (state.command.size() + 1) * sizeof(wchar_t) &&
               CompareStringOrdinal(value, -1, state.command.c_str(), -1, TRUE) == CSTR_EQUAL) {
        state.enabled = true;
    } else {
        // A different portable copy or unrelated command owns this name.
        state.error = ERROR_ALREADY_EXISTS;
    }
    return state;
}

inline void toggle(HWND owner) {
    const State state = query();
    LSTATUS result = state.error;
    if (result == ERROR_SUCCESS) {
        if (state.enabled) {
            result = RegDeleteKeyValueW(HKEY_CURRENT_USER, RUN_KEY, VALUE_NAME);
            if (result == ERROR_FILE_NOT_FOUND) return;
        } else {
            result = RegSetKeyValueW(HKEY_CURRENT_USER, RUN_KEY, VALUE_NAME, REG_SZ,
                                     state.command.c_str(),
                                     static_cast<DWORD>((state.command.size() + 1) * sizeof(wchar_t)));
        }
    }
    if (result == ERROR_SUCCESS) return;

    std::wstring message;
    if (result == ERROR_FILENAME_EXCED_RANGE) {
        message = L"启动命令超过 260 个字符，请将程序移到较短的路径后重试。";
    } else if (result == ERROR_ALREADY_EXISTS) {
        message = L"已有同名启动项指向其他命令。请先在原位置关闭自启，或检查当前用户的启动项。";
    } else {
        message = L"无法更改当前用户的启动项，请检查系统权限或策略。\n错误代码 " + std::to_wstring(result);
    }
    MessageBoxW(owner, message.c_str(), L"龙泡泡 · 开机自启", MB_OK | MB_ICONWARNING);
}

} // namespace shu::startup
