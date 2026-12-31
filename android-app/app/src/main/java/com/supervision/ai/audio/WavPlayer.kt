package com.supervision.ai.audio

import android.media.AudioAttributes
import android.media.MediaPlayer
import java.io.File

/** Plays a WAV byte array returned by the local TTS job through Android's speaker. */
class WavPlayer(private val cacheDir: File) {
    private var player: MediaPlayer? = null
    private var tempFile: File? = null

    fun play(wav: ByteArray, onComplete: () -> Unit): Boolean {
        stop()
        val file = try {
            File.createTempFile("supervision-tts-", ".wav", cacheDir).also { it.writeBytes(wav) }
        } catch (_: Exception) {
            return false
        }
        val mediaPlayer = MediaPlayer()
        return try {
            mediaPlayer.setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            mediaPlayer.setDataSource(file.absolutePath)
            mediaPlayer.prepare()
            mediaPlayer.setOnCompletionListener { finished ->
                release(finished, file)
                onComplete()
            }
            mediaPlayer.setOnErrorListener { failed, _, _ ->
                release(failed, file)
                onComplete()
                true
            }
            mediaPlayer.start()
            player = mediaPlayer
            tempFile = file
            true
        } catch (_: Exception) {
            try {
                mediaPlayer.release()
            } catch (_: Exception) {
                // Ignore release errors after a failed prepare/start.
            }
            file.delete()
            false
        }
    }

    private fun release(mediaPlayer: MediaPlayer, file: File) {
        try {
            mediaPlayer.release()
        } catch (_: Exception) {
            // Best-effort release.
        }
        file.delete()
        if (player === mediaPlayer) {
            player = null
            tempFile = null
        }
    }

    fun stop() {
        val current = player
        val file = tempFile
        player = null
        tempFile = null
        if (current != null) {
            try {
                current.stop()
            } catch (_: Exception) {
                // Already stopped/completed.
            }
            try {
                current.release()
            } catch (_: Exception) {
                // Best-effort release.
            }
        }
        file?.delete()
    }

    fun isPlaying(): Boolean = try {
        player?.isPlaying == true
    } catch (_: Exception) {
        false
    }
}
