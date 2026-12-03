Shader "Galagern/AtlasSurface"
{
    SubShader
    {
        Tags { "RenderType"="Opaque" }
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fog
            #include "UnityCG.cginc"

            struct Vertex { float4 position : POSITION; fixed4 color : COLOR; };
            struct Pixel {
                float4 position : SV_POSITION;
                fixed4 color : COLOR;
                UNITY_FOG_COORDS(0)
            };
            Pixel vert(Vertex source)
            {
                Pixel pixel;
                pixel.position = UnityObjectToClipPos(source.position);
                pixel.color = source.color;
                UNITY_TRANSFER_FOG(pixel, pixel.position);
                return pixel;
            }
            fixed4 frag(Pixel pixel) : SV_Target
            {
                fixed4 color = pixel.color;
                UNITY_APPLY_FOG(pixel.fogCoord, color);
                return color;
            }
            ENDCG
        }
    }
}
