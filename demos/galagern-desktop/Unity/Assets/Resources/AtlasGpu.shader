Shader "Galagern/AtlasGpu"
{
    Properties
    {
        _Atlas ("Shared atlas", 2D) = "black" {}
        _Available ("Atlas ready", Float) = 0
    }
    SubShader
    {
        Tags { "RenderType"="Opaque" }
        Pass
        {
            CGPROGRAM
            #pragma target 4.5
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fog
            #include "UnityCG.cginc"

            Texture2D<float4> _Atlas;
            float _Available;
            struct Vertex {
                float4 position : POSITION;
                fixed4 color : COLOR;
                float3 cell : TEXCOORD0;
            };
            struct Pixel {
                float4 position : SV_POSITION;
                fixed4 color : COLOR;
                float visibility : TEXCOORD1;
                UNITY_FOG_COORDS(0)
            };
            Pixel vert(Vertex source)
            {
                float4 data = _Atlas.Load(int3(source.cell.xy, 0));
                float height = 0.23 + data.a * 255.0 * 0.039;
                float localHeight = source.position.y + 0.8;
                source.position.y = min(localHeight, 1.0) * height
                    + max(localHeight - 1.0, 0.0) - 0.8;
                Pixel pixel;
                pixel.position = UnityObjectToClipPos(source.position);
                pixel.color = fixed4(lerp(data.rgb, 1.0, source.cell.z * 0.38), 1) * source.color;
                pixel.visibility = data.a * _Available;
                UNITY_TRANSFER_FOG(pixel, pixel.position);
                return pixel;
            }
            fixed4 frag(Pixel pixel) : SV_Target
            {
                clip(pixel.visibility - (0.5 / 255.0));
                fixed4 color = pixel.color;
                UNITY_APPLY_FOG(pixel.fogCoord, color);
                return color;
            }
            ENDCG
        }
    }
}
