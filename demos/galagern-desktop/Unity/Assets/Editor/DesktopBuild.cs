using System;
using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class DesktopBuild
{
    private const string ScenePath = "Assets/LiveDesktop.unity";

    [MenuItem("Galagern/Open Live Desktop")]
    public static void OpenScene()
    {
        if (File.Exists(ScenePath))
        {
            EditorSceneManager.OpenScene(ScenePath);
            return;
        }
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        new GameObject("Galagern").AddComponent<LiveDesktop>();
        EditorSceneManager.SaveScene(scene, ScenePath);
    }

    public static void Build()
    {
        OpenScene();
        PlayerSettings.productName = "Galagern Live Desktop";
        PlayerSettings.defaultScreenWidth = 1280;
        PlayerSettings.defaultScreenHeight = 800;
        PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
        PlayerSettings.runInBackground = true;
        string output = Environment.GetEnvironmentVariable("GALAGERN_PLAYER_PATH");
        if (string.IsNullOrEmpty(output))
            throw new InvalidOperationException("Set GALAGERN_PLAYER_PATH to the output executable.");
        Directory.CreateDirectory(Path.GetDirectoryName(output));
        BuildReport report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
        {
            scenes = new[] { ScenePath },
            locationPathName = output,
            target = BuildTarget.StandaloneWindows64,
            options = BuildOptions.None
        });
        if (report.summary.result != BuildResult.Succeeded)
            throw new InvalidOperationException(report.summary.result.ToString());
    }
}
