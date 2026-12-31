package com.supervision.ai.audio

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class WavFormatTest {
    @Test
    fun wavHeader_hasStandardPcm16MonoFields() {
        val header = wavHeader(pcmBytes = 32_000, sampleRate = 16_000, channels = 1, bitsPerSample = 16)
        assertEquals(44, header.size)
        assertEquals("RIFF", String(header, 0, 4, Charsets.US_ASCII))
        assertEquals("WAVE", String(header, 8, 4, Charsets.US_ASCII))
        assertEquals("fmt ", String(header, 12, 4, Charsets.US_ASCII))
        assertEquals("data", String(header, 36, 4, Charsets.US_ASCII))

        val buffer = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(36 + 32_000, buffer.getInt(4))
        assertEquals(16, buffer.getInt(16))
        assertEquals(1.toShort(), buffer.getShort(20))
        assertEquals(1.toShort(), buffer.getShort(22))
        assertEquals(16_000, buffer.getInt(24))
        assertEquals(32_000, buffer.getInt(28))
        assertEquals(2.toShort(), buffer.getShort(32))
        assertEquals(16.toShort(), buffer.getShort(34))
        assertEquals(32_000, buffer.getInt(40))
    }

    @Test
    fun pcm16Wav_wrapsPayloadAfterHeader() {
        val pcm = byteArrayOf(1, 2, 3, 4, 5, 6)
        val wav = pcm16Wav(pcm, sampleRate = 16_000)
        assertEquals(50, wav.size)
        assertArrayEquals(wavHeader(6, 16_000), wav.copyOfRange(0, 44))
        assertArrayEquals(pcm, wav.copyOfRange(44, wav.size))
        assertEquals(16_000, ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN).getInt(24))
    }

    @Test
    fun pcm16Wav_emptyPayloadIsStillAValidHeader() {
        val wav = pcm16Wav(ByteArray(0))
        assertEquals(44, wav.size)
        assertEquals(36, ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN).getInt(4))
    }
}
