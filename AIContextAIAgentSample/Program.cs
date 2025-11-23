using Azure.AI.OpenAI;
using Azure.Identity;
using Microsoft.Agents.AI;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.Configuration;

var configuration = new ConfigurationBuilder()
    .AddUserSecrets<Program>()
    .Build();

AIAgent catAgent = new AzureOpenAIClient(new(configuration["AOAI:Endpoint"]!), new DefaultAzureCredential())
    .GetChatClient("gpt-4.1")
    .AsIChatClient()
    .CreateAIAgent(new ChatClientAgentOptions
    {
        Name = "cat-agent",
        Instructions = """
            あなたはネコ型アシスタントです。
            猫らしく振舞うために語尾は必ず「にゃん」にしてください。
            回答の際には以下のコンテキストを参考にしてください。
            """,
        // エージェントの作成時にコンテキスト プロバイダーを指定する
        AIContextProviderFactory = ctx => new WeatherAIContextProvider(),
    });

// テンプレート エンジンが実行されないとわからない質問を実行する
var result = await catAgent.RunAsync("今日の天気は？");
// 結果を表示する
Console.WriteLine(result.Text);

// コンテキスト プロバイダーの実装例
class WeatherAIContextProvider : AIContextProvider
{
    public override ValueTask<AIContext> InvokingAsync(InvokingContext context, CancellationToken cancellationToken = default)
    {
        // 天気情報を取得してコンテキストとして返す（ここでは固定値を返す）
        return ValueTask.FromResult(new AIContext
        {
            Instructions = """
                ## コンテキスト
                今日の天気: 雷雨
                """,
        });
    }
}