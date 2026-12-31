package com.supervision.ai

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import com.supervision.ai.ui.AppViewModel
import com.supervision.ai.ui.SuperVisionApp
import com.supervision.ai.ui.theme.SuperVisionTheme

class MainActivity : ComponentActivity() {
    private val viewModel: AppViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            SuperVisionTheme {
                SuperVisionApp(viewModel)
            }
        }
    }
}
