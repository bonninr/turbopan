// Correctly rounded decimal to double conversion (Clinger's fast path and the
// Eisel-Lemire algorithm, Software: Practice and Experience 51(8), 2021).
#pragma once

#include <bit>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace turbopan::csv {

// The 128 most significant bits of 5^q: rounded down, or up from 5^-27 to 5^-1.
struct Pow5 {
  std::uint64_t hi, lo;
};
inline constexpr int kMinPow5 = -100, kMaxPow5 = 100;
inline constexpr Pow5 kPow5[] = {
    {0xDFF9772470297EBDull, 0x59787E2B93BC56F7ull},  // 5^-100
    {0x8BFBEA76C619EF36ull, 0x57EB4EDB3C55B65Aull},  // 5^-99
    {0xAEFAE51477A06B03ull, 0xEDE622920B6B23F1ull},  // 5^-98
    {0xDAB99E59958885C4ull, 0xE95FAB368E45ECEDull},  // 5^-97
    {0x88B402F7FD75539Bull, 0x11DBCB0218EBB414ull},  // 5^-96
    {0xAAE103B5FCD2A881ull, 0xD652BDC29F26A119ull},  // 5^-95
    {0xD59944A37C0752A2ull, 0x4BE76D3346F0495Full},  // 5^-94
    {0x857FCAE62D8493A5ull, 0x6F70A4400C562DDBull},  // 5^-93
    {0xA6DFBD9FB8E5B88Eull, 0xCB4CCD500F6BB952ull},  // 5^-92
    {0xD097AD07A71F26B2ull, 0x7E2000A41346A7A7ull},  // 5^-91
    {0x825ECC24C873782Full, 0x8ED400668C0C28C8ull},  // 5^-90
    {0xA2F67F2DFA90563Bull, 0x728900802F0F32FAull},  // 5^-89
    {0xCBB41EF979346BCAull, 0x4F2B40A03AD2FFB9ull},  // 5^-88
    {0xFEA126B7D78186BCull, 0xE2F610C84987BFA8ull},  // 5^-87
    {0x9F24B832E6B0F436ull, 0x0DD9CA7D2DF4D7C9ull},  // 5^-86
    {0xC6EDE63FA05D3143ull, 0x91503D1C79720DBBull},  // 5^-85
    {0xF8A95FCF88747D94ull, 0x75A44C6397CE912Aull},  // 5^-84
    {0x9B69DBE1B548CE7Cull, 0xC986AFBE3EE11ABAull},  // 5^-83
    {0xC24452DA229B021Bull, 0xFBE85BADCE996168ull},  // 5^-82
    {0xF2D56790AB41C2A2ull, 0xFAE27299423FB9C3ull},  // 5^-81
    {0x97C560BA6B0919A5ull, 0xDCCD879FC967D41Aull},  // 5^-80
    {0xBDB6B8E905CB600Full, 0x5400E987BBC1C920ull},  // 5^-79
    {0xED246723473E3813ull, 0x290123E9AAB23B68ull},  // 5^-78
    {0x9436C0760C86E30Bull, 0xF9A0B6720AAF6521ull},  // 5^-77
    {0xB94470938FA89BCEull, 0xF808E40E8D5B3E69ull},  // 5^-76
    {0xE7958CB87392C2C2ull, 0xB60B1D1230B20E04ull},  // 5^-75
    {0x90BD77F3483BB9B9ull, 0xB1C6F22B5E6F48C2ull},  // 5^-74
    {0xB4ECD5F01A4AA828ull, 0x1E38AEB6360B1AF3ull},  // 5^-73
    {0xE2280B6C20DD5232ull, 0x25C6DA63C38DE1B0ull},  // 5^-72
    {0x8D590723948A535Full, 0x579C487E5A38AD0Eull},  // 5^-71
    {0xB0AF48EC79ACE837ull, 0x2D835A9DF0C6D851ull},  // 5^-70
    {0xDCDB1B2798182244ull, 0xF8E431456CF88E65ull},  // 5^-69
    {0x8A08F0F8BF0F156Bull, 0x1B8E9ECB641B58FFull},  // 5^-68
    {0xAC8B2D36EED2DAC5ull, 0xE272467E3D222F3Full},  // 5^-67
    {0xD7ADF884AA879177ull, 0x5B0ED81DCC6ABB0Full},  // 5^-66
    {0x86CCBB52EA94BAEAull, 0x98E947129FC2B4E9ull},  // 5^-65
    {0xA87FEA27A539E9A5ull, 0x3F2398D747B36224ull},  // 5^-64
    {0xD29FE4B18E88640Eull, 0x8EEC7F0D19A03AADull},  // 5^-63
    {0x83A3EEEEF9153E89ull, 0x1953CF68300424ACull},  // 5^-62
    {0xA48CEAAAB75A8E2Bull, 0x5FA8C3423C052DD7ull},  // 5^-61
    {0xCDB02555653131B6ull, 0x3792F412CB06794Dull},  // 5^-60
    {0x808E17555F3EBF11ull, 0xE2BBD88BBEE40BD0ull},  // 5^-59
    {0xA0B19D2AB70E6ED6ull, 0x5B6ACEAEAE9D0EC4ull},  // 5^-58
    {0xC8DE047564D20A8Bull, 0xF245825A5A445275ull},  // 5^-57
    {0xFB158592BE068D2Eull, 0xEED6E2F0F0D56712ull},  // 5^-56
    {0x9CED737BB6C4183Dull, 0x55464DD69685606Bull},  // 5^-55
    {0xC428D05AA4751E4Cull, 0xAA97E14C3C26B886ull},  // 5^-54
    {0xF53304714D9265DFull, 0xD53DD99F4B3066A8ull},  // 5^-53
    {0x993FE2C6D07B7FABull, 0xE546A8038EFE4029ull},  // 5^-52
    {0xBF8FDB78849A5F96ull, 0xDE98520472BDD033ull},  // 5^-51
    {0xEF73D256A5C0F77Cull, 0x963E66858F6D4440ull},  // 5^-50
    {0x95A8637627989AADull, 0xDDE7001379A44AA8ull},  // 5^-49
    {0xBB127C53B17EC159ull, 0x5560C018580D5D52ull},  // 5^-48
    {0xE9D71B689DDE71AFull, 0xAAB8F01E6E10B4A6ull},  // 5^-47
    {0x9226712162AB070Dull, 0xCAB3961304CA70E8ull},  // 5^-46
    {0xB6B00D69BB55C8D1ull, 0x3D607B97C5FD0D22ull},  // 5^-45
    {0xE45C10C42A2B3B05ull, 0x8CB89A7DB77C506Aull},  // 5^-44
    {0x8EB98A7A9A5B04E3ull, 0x77F3608E92ADB242ull},  // 5^-43
    {0xB267ED1940F1C61Cull, 0x55F038B237591ED3ull},  // 5^-42
    {0xDF01E85F912E37A3ull, 0x6B6C46DEC52F6688ull},  // 5^-41
    {0x8B61313BBABCE2C6ull, 0x2323AC4B3B3DA015ull},  // 5^-40
    {0xAE397D8AA96C1B77ull, 0xABEC975E0A0D081Aull},  // 5^-39
    {0xD9C7DCED53C72255ull, 0x96E7BD358C904A21ull},  // 5^-38
    {0x881CEA14545C7575ull, 0x7E50D64177DA2E54ull},  // 5^-37
    {0xAA242499697392D2ull, 0xDDE50BD1D5D0B9E9ull},  // 5^-36
    {0xD4AD2DBFC3D07787ull, 0x955E4EC64B44E864ull},  // 5^-35
    {0x84EC3C97DA624AB4ull, 0xBD5AF13BEF0B113Eull},  // 5^-34
    {0xA6274BBDD0FADD61ull, 0xECB1AD8AEACDD58Eull},  // 5^-33
    {0xCFB11EAD453994BAull, 0x67DE18EDA5814AF2ull},  // 5^-32
    {0x81CEB32C4B43FCF4ull, 0x80EACF948770CED7ull},  // 5^-31
    {0xA2425FF75E14FC31ull, 0xA1258379A94D028Dull},  // 5^-30
    {0xCAD2F7F5359A3B3Eull, 0x096EE45813A04330ull},  // 5^-29
    {0xFD87B5F28300CA0Dull, 0x8BCA9D6E188853FCull},  // 5^-28
    {0x9E74D1B791E07E48ull, 0x775EA264CF55347Eull},  // 5^-27
    {0xC612062576589DDAull, 0x95364AFE032A819Eull},  // 5^-26
    {0xF79687AED3EEC551ull, 0x3A83DDBD83F52205ull},  // 5^-25
    {0x9ABE14CD44753B52ull, 0xC4926A9672793543ull},  // 5^-24
    {0xC16D9A0095928A27ull, 0x75B7053C0F178294ull},  // 5^-23
    {0xF1C90080BAF72CB1ull, 0x5324C68B12DD6339ull},  // 5^-22
    {0x971DA05074DA7BEEull, 0xD3F6FC16EBCA5E04ull},  // 5^-21
    {0xBCE5086492111AEAull, 0x88F4BB1CA6BCF585ull},  // 5^-20
    {0xEC1E4A7DB69561A5ull, 0x2B31E9E3D06C32E6ull},  // 5^-19
    {0x9392EE8E921D5D07ull, 0x3AFF322E62439FD0ull},  // 5^-18
    {0xB877AA3236A4B449ull, 0x09BEFEB9FAD487C3ull},  // 5^-17
    {0xE69594BEC44DE15Bull, 0x4C2EBE687989A9B4ull},  // 5^-16
    {0x901D7CF73AB0ACD9ull, 0x0F9D37014BF60A11ull},  // 5^-15
    {0xB424DC35095CD80Full, 0x538484C19EF38C95ull},  // 5^-14
    {0xE12E13424BB40E13ull, 0x2865A5F206B06FBAull},  // 5^-13
    {0x8CBCCC096F5088CBull, 0xF93F87B7442E45D4ull},  // 5^-12
    {0xAFEBFF0BCB24AAFEull, 0xF78F69A51539D749ull},  // 5^-11
    {0xDBE6FECEBDEDD5BEull, 0xB573440E5A884D1Cull},  // 5^-10
    {0x89705F4136B4A597ull, 0x31680A88F8953031ull},  // 5^-9
    {0xABCC77118461CEFCull, 0xFDC20D2B36BA7C3Eull},  // 5^-8
    {0xD6BF94D5E57A42BCull, 0x3D32907604691B4Dull},  // 5^-7
    {0x8637BD05AF6C69B5ull, 0xA63F9A49C2C1B110ull},  // 5^-6
    {0xA7C5AC471B478423ull, 0x0FCF80DC33721D54ull},  // 5^-5
    {0xD1B71758E219652Bull, 0xD3C36113404EA4A9ull},  // 5^-4
    {0x83126E978D4FDF3Bull, 0x645A1CAC083126EAull},  // 5^-3
    {0xA3D70A3D70A3D70Aull, 0x3D70A3D70A3D70A4ull},  // 5^-2
    {0xCCCCCCCCCCCCCCCCull, 0xCCCCCCCCCCCCCCCDull},  // 5^-1
    {0x8000000000000000ull, 0x0000000000000000ull},  // 5^0
    {0xA000000000000000ull, 0x0000000000000000ull},  // 5^1
    {0xC800000000000000ull, 0x0000000000000000ull},  // 5^2
    {0xFA00000000000000ull, 0x0000000000000000ull},  // 5^3
    {0x9C40000000000000ull, 0x0000000000000000ull},  // 5^4
    {0xC350000000000000ull, 0x0000000000000000ull},  // 5^5
    {0xF424000000000000ull, 0x0000000000000000ull},  // 5^6
    {0x9896800000000000ull, 0x0000000000000000ull},  // 5^7
    {0xBEBC200000000000ull, 0x0000000000000000ull},  // 5^8
    {0xEE6B280000000000ull, 0x0000000000000000ull},  // 5^9
    {0x9502F90000000000ull, 0x0000000000000000ull},  // 5^10
    {0xBA43B74000000000ull, 0x0000000000000000ull},  // 5^11
    {0xE8D4A51000000000ull, 0x0000000000000000ull},  // 5^12
    {0x9184E72A00000000ull, 0x0000000000000000ull},  // 5^13
    {0xB5E620F480000000ull, 0x0000000000000000ull},  // 5^14
    {0xE35FA931A0000000ull, 0x0000000000000000ull},  // 5^15
    {0x8E1BC9BF04000000ull, 0x0000000000000000ull},  // 5^16
    {0xB1A2BC2EC5000000ull, 0x0000000000000000ull},  // 5^17
    {0xDE0B6B3A76400000ull, 0x0000000000000000ull},  // 5^18
    {0x8AC7230489E80000ull, 0x0000000000000000ull},  // 5^19
    {0xAD78EBC5AC620000ull, 0x0000000000000000ull},  // 5^20
    {0xD8D726B7177A8000ull, 0x0000000000000000ull},  // 5^21
    {0x878678326EAC9000ull, 0x0000000000000000ull},  // 5^22
    {0xA968163F0A57B400ull, 0x0000000000000000ull},  // 5^23
    {0xD3C21BCECCEDA100ull, 0x0000000000000000ull},  // 5^24
    {0x84595161401484A0ull, 0x0000000000000000ull},  // 5^25
    {0xA56FA5B99019A5C8ull, 0x0000000000000000ull},  // 5^26
    {0xCECB8F27F4200F3Aull, 0x0000000000000000ull},  // 5^27
    {0x813F3978F8940984ull, 0x4000000000000000ull},  // 5^28
    {0xA18F07D736B90BE5ull, 0x5000000000000000ull},  // 5^29
    {0xC9F2C9CD04674EDEull, 0xA400000000000000ull},  // 5^30
    {0xFC6F7C4045812296ull, 0x4D00000000000000ull},  // 5^31
    {0x9DC5ADA82B70B59Dull, 0xF020000000000000ull},  // 5^32
    {0xC5371912364CE305ull, 0x6C28000000000000ull},  // 5^33
    {0xF684DF56C3E01BC6ull, 0xC732000000000000ull},  // 5^34
    {0x9A130B963A6C115Cull, 0x3C7F400000000000ull},  // 5^35
    {0xC097CE7BC90715B3ull, 0x4B9F100000000000ull},  // 5^36
    {0xF0BDC21ABB48DB20ull, 0x1E86D40000000000ull},  // 5^37
    {0x96769950B50D88F4ull, 0x1314448000000000ull},  // 5^38
    {0xBC143FA4E250EB31ull, 0x17D955A000000000ull},  // 5^39
    {0xEB194F8E1AE525FDull, 0x5DCFAB0800000000ull},  // 5^40
    {0x92EFD1B8D0CF37BEull, 0x5AA1CAE500000000ull},  // 5^41
    {0xB7ABC627050305ADull, 0xF14A3D9E40000000ull},  // 5^42
    {0xE596B7B0C643C719ull, 0x6D9CCD05D0000000ull},  // 5^43
    {0x8F7E32CE7BEA5C6Full, 0xE4820023A2000000ull},  // 5^44
    {0xB35DBF821AE4F38Bull, 0xDDA2802C8A800000ull},  // 5^45
    {0xE0352F62A19E306Eull, 0xD50B2037AD200000ull},  // 5^46
    {0x8C213D9DA502DE45ull, 0x4526F422CC340000ull},  // 5^47
    {0xAF298D050E4395D6ull, 0x9670B12B7F410000ull},  // 5^48
    {0xDAF3F04651D47B4Cull, 0x3C0CDD765F114000ull},  // 5^49
    {0x88D8762BF324CD0Full, 0xA5880A69FB6AC800ull},  // 5^50
    {0xAB0E93B6EFEE0053ull, 0x8EEA0D047A457A00ull},  // 5^51
    {0xD5D238A4ABE98068ull, 0x72A4904598D6D880ull},  // 5^52
    {0x85A36366EB71F041ull, 0x47A6DA2B7F864750ull},  // 5^53
    {0xA70C3C40A64E6C51ull, 0x999090B65F67D924ull},  // 5^54
    {0xD0CF4B50CFE20765ull, 0xFFF4B4E3F741CF6Dull},  // 5^55
    {0x82818F1281ED449Full, 0xBFF8F10E7A8921A4ull},  // 5^56
    {0xA321F2D7226895C7ull, 0xAFF72D52192B6A0Dull},  // 5^57
    {0xCBEA6F8CEB02BB39ull, 0x9BF4F8A69F764490ull},  // 5^58
    {0xFEE50B7025C36A08ull, 0x02F236D04753D5B4ull},  // 5^59
    {0x9F4F2726179A2245ull, 0x01D762422C946590ull},  // 5^60
    {0xC722F0EF9D80AAD6ull, 0x424D3AD2B7B97EF5ull},  // 5^61
    {0xF8EBAD2B84E0D58Bull, 0xD2E0898765A7DEB2ull},  // 5^62
    {0x9B934C3B330C8577ull, 0x63CC55F49F88EB2Full},  // 5^63
    {0xC2781F49FFCFA6D5ull, 0x3CBF6B71C76B25FBull},  // 5^64
    {0xF316271C7FC3908Aull, 0x8BEF464E3945EF7Aull},  // 5^65
    {0x97EDD871CFDA3A56ull, 0x97758BF0E3CBB5ACull},  // 5^66
    {0xBDE94E8E43D0C8ECull, 0x3D52EEED1CBEA317ull},  // 5^67
    {0xED63A231D4C4FB27ull, 0x4CA7AAA863EE4BDDull},  // 5^68
    {0x945E455F24FB1CF8ull, 0x8FE8CAA93E74EF6Aull},  // 5^69
    {0xB975D6B6EE39E436ull, 0xB3E2FD538E122B44ull},  // 5^70
    {0xE7D34C64A9C85D44ull, 0x60DBBCA87196B616ull},  // 5^71
    {0x90E40FBEEA1D3A4Aull, 0xBC8955E946FE31CDull},  // 5^72
    {0xB51D13AEA4A488DDull, 0x6BABAB6398BDBE41ull},  // 5^73
    {0xE264589A4DCDAB14ull, 0xC696963C7EED2DD1ull},  // 5^74
    {0x8D7EB76070A08AECull, 0xFC1E1DE5CF543CA2ull},  // 5^75
    {0xB0DE65388CC8ADA8ull, 0x3B25A55F43294BCBull},  // 5^76
    {0xDD15FE86AFFAD912ull, 0x49EF0EB713F39EBEull},  // 5^77
    {0x8A2DBF142DFCC7ABull, 0x6E3569326C784337ull},  // 5^78
    {0xACB92ED9397BF996ull, 0x49C2C37F07965404ull},  // 5^79
    {0xD7E77A8F87DAF7FBull, 0xDC33745EC97BE906ull},  // 5^80
    {0x86F0AC99B4E8DAFDull, 0x69A028BB3DED71A3ull},  // 5^81
    {0xA8ACD7C0222311BCull, 0xC40832EA0D68CE0Cull},  // 5^82
    {0xD2D80DB02AABD62Bull, 0xF50A3FA490C30190ull},  // 5^83
    {0x83C7088E1AAB65DBull, 0x792667C6DA79E0FAull},  // 5^84
    {0xA4B8CAB1A1563F52ull, 0x577001B891185938ull},  // 5^85
    {0xCDE6FD5E09ABCF26ull, 0xED4C0226B55E6F86ull},  // 5^86
    {0x80B05E5AC60B6178ull, 0x544F8158315B05B4ull},  // 5^87
    {0xA0DC75F1778E39D6ull, 0x696361AE3DB1C721ull},  // 5^88
    {0xC913936DD571C84Cull, 0x03BC3A19CD1E38E9ull},  // 5^89
    {0xFB5878494ACE3A5Full, 0x04AB48A04065C723ull},  // 5^90
    {0x9D174B2DCEC0E47Bull, 0x62EB0D64283F9C76ull},  // 5^91
    {0xC45D1DF942711D9Aull, 0x3BA5D0BD324F8394ull},  // 5^92
    {0xF5746577930D6500ull, 0xCA8F44EC7EE36479ull},  // 5^93
    {0x9968BF6ABBE85F20ull, 0x7E998B13CF4E1ECBull},  // 5^94
    {0xBFC2EF456AE276E8ull, 0x9E3FEDD8C321A67Eull},  // 5^95
    {0xEFB3AB16C59B14A2ull, 0xC5CFE94EF3EA101Eull},  // 5^96
    {0x95D04AEE3B80ECE5ull, 0xBBA1F1D158724A12ull},  // 5^97
    {0xBB445DA9CA61281Full, 0x2A8A6E45AE8EDC97ull},  // 5^98
    {0xEA1575143CF97226ull, 0xF52D09D71A3293BDull},  // 5^99
    {0x924D692CA61BE758ull, 0x593C2626705F9C56ull},  // 5^100
};

inline std::uint64_t multiply(std::uint64_t a, std::uint64_t b, std::uint64_t* high) {
#if defined(_MSC_VER) && !defined(__clang__)
#if defined(_M_X64)
  return _umul128(a, b, high);
#else
  *high = __umulh(a, b);
  return a * b;
#endif
#else
  const unsigned __int128 p = static_cast<unsigned __int128>(a) * b;
  *high = static_cast<std::uint64_t>(p >> 64);
  return static_cast<std::uint64_t>(p);
#endif
}

// *out = w * 10^q, rounded to nearest even. False when out of range for the
// tables; every result within them is a normal number.
inline bool decimal_to_double(std::uint64_t w, std::int64_t q, bool negative, double* out) {
  static constexpr double kTens[] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
                                     1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
  if (w <= std::uint64_t{1} << 53 && q >= -22 && q <= 22) {
    const double v = q < 0 ? static_cast<double>(w) / kTens[-q] : static_cast<double>(w) * kTens[q];
    *out = negative ? -v : v;
    return true;
  }
  if (w == 0) {
    *out = negative ? -0.0 : 0.0;
    return true;
  }
  if (q < kMinPow5 || q > kMaxPow5) return false;
  const int zeros = std::countl_zero(w);
  w <<= zeros;
  const Pow5& five = kPow5[q - kMinPow5];
  std::uint64_t high, low = multiply(w, five.hi, &high);
  if ((high & 0x1FF) == 0x1FF) {
    std::uint64_t carry;
    multiply(w, five.lo, &carry);
    low += carry;
    if (carry > low) ++high;
  }
  if (low == ~std::uint64_t{0} && (q < -27 || q > 55)) return false;
  const int upper = static_cast<int>(high >> 63);
  const int shift = upper + 9;
  std::uint64_t mantissa = high >> shift;
  std::int64_t exponent = ((217706 * q) >> 16) + 63 + upper - zeros + 1023;
  if (low <= 1 && q >= -4 && q <= 23 && (mantissa & 3) == 1 && (mantissa << shift) == high)
    mantissa &= ~std::uint64_t{1};  // exactly halfway: to even
  mantissa = (mantissa + (mantissa & 1)) >> 1;
  if (mantissa >= std::uint64_t{2} << 52) {
    mantissa = std::uint64_t{1} << 52;
    ++exponent;
  }
  mantissa &= ~(std::uint64_t{1} << 52);
  *out = std::bit_cast<double>(mantissa | static_cast<std::uint64_t>(exponent) << 52 |
                               (negative ? std::uint64_t{1} << 63 : 0));
  return true;
}

// The number that 8 ASCII digits less '0' make, the first in the lowest byte.
inline std::uint32_t eight_digits(std::uint64_t v) {
  v = v * 10 + (v >> 8);
  return static_cast<std::uint32_t>(
      ((v & 0x000000FF000000FFull) * 0x000F424000000064ull + ((v >> 16) & 0x000000FF000000FFull) * 0x0000271000000001ull) >> 32);
}

// Appends the digits at p to w, eight at a time, and returns their end. The
// byte at `end` is no digit, and 8 bytes from there can be read.
inline const char* read_digits(const char* p, const char* end, std::uint64_t& w) {
  if constexpr (std::endian::native == std::endian::little) {
    static constexpr std::uint64_t kTens[] = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000};
    for (;; p += 8) {
      std::uint64_t v;
      std::memcpy(&v, p, 8);
      // The lowest byte marked is the first that is no digit: a carry or a
      // borrow only reaches the bytes above it.
      const std::uint64_t other = ((v + 0x4646464646464646ull) | (v - 0x3030303030303030ull)) & 0x8080808080808080ull;
      if (other == 0) {
        w = w * 100000000 + eight_digits(v - 0x3030303030303030ull);
        continue;
      }
      const int digits = std::countr_zero(other) / 8;
      if (digits == 0) return p;
      // As the last ones of eight, after zeros.
      w = w * kTens[digits] + eight_digits((v & 0x0F0F0F0F0F0F0F0Full) << (64 - 8 * digits));
      return p + digits;
    }
  }
  for (; p < end && static_cast<unsigned char>(*p - '0') < 10; ++p) w = w * 10 + static_cast<std::uint64_t>(*p - '0');
  return p;
}

}  // namespace turbopan::csv
