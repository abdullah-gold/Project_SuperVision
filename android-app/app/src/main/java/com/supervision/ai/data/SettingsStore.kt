package com.supervision.ai.data

import android.content.Context
import androidx.core.content.edit
import java.util.UUID

/**
 * Private device storage for the local server URL, API token and a stable chat session id.
 *
 * The token is kept in app-private SharedPreferences (not world-readable, excluded from
 * backup) and is never written to logs. Phase 14 requires HTTPS/WSS with the bundled
 * local CA; cleartext HTTP is blocked by the Android network security config.
 */
class SettingsStore(context: Context) {
    private val prefs = context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun load(): ConnectionConfig = ConnectionConfig(
        baseUrl = prefs.getString(KEY_BASE_URL, null) ?: DEFAULT_BASE_URL,
        token = prefs.getString(KEY_TOKEN, null).orEmpty(),
    )

    fun save(config: ConnectionConfig) {
        prefs.edit {
            putString(KEY_BASE_URL, config.baseUrl.trim())
            putString(KEY_TOKEN, config.token.trim())
        }
    }

    fun sessionId(): String {
        val existing = prefs.getString(KEY_SESSION_ID, null)
        if (!existing.isNullOrBlank()) return existing
        val created = "android-" + UUID.randomUUID().toString().take(8)
        prefs.edit { putString(KEY_SESSION_ID, created) }
        return created
    }

    fun clearToken() {
        prefs.edit { remove(KEY_TOKEN) }
    }

    companion object {
        const val DEFAULT_BASE_URL = "https://10.0.2.2:8443"
        private const val PREFS_NAME = "supervision_settings"
        private const val KEY_BASE_URL = "server_url"
        private const val KEY_TOKEN = "api_token"
        private const val KEY_SESSION_ID = "session_id"
    }
}
